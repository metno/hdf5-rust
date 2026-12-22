use std::borrow::Borrow;
use std::cmp::{Ordering, PartialEq, PartialOrd};
use std::fmt::{self, Debug, Display};
use std::ops::Deref;
use std::ptr::{addr_of, addr_of_mut};

use hdf5_sys::h5t::{
    H5T_VARIABLE, H5T_cdata_t, H5T_class_t, H5T_cset_t, H5T_order_t, H5T_pad_t, H5T_sign_t,
    H5T_str_t, H5Tarray_create2, H5Tcommitted, H5Tcompiler_conv, H5Tcopy, H5Tcreate,
    H5Tdetect_class, H5Tenum_create, H5Tenum_insert, H5Tequal, H5Tfind, H5Tget_array_dims2,
    H5Tget_array_ndims, H5Tget_class, H5Tget_cset, H5Tget_member_name, H5Tget_member_offset,
    H5Tget_member_type, H5Tget_member_value, H5Tget_nmembers, H5Tget_order, H5Tget_sign,
    H5Tget_size, H5Tget_super, H5Tinsert, H5Tis_variable_str, H5Tset_cset, H5Tset_order,
    H5Tset_size, H5Tset_strpad, H5Tvlen_create,
};
use hdf5_types::{
    CompoundField, CompoundType, EnumMember, EnumType, FloatSize, H5Type, IntSize, TypeDescriptor,
};

use crate::globals::{H5T_C_S1, H5T_NATIVE_INT, H5T_NATIVE_INT8};
use crate::internal_prelude::*;

mod bitfield;
mod compound;
mod enumeration;
mod float;
mod integer;
mod string;

pub use self::bitfield::{BitfieldLayout, BitfieldLayoutBuilder};
pub use self::compound::CompoundMember;
pub use self::enumeration::{EncodedEnumVariant, EnumVariant};
pub use self::float::{FloatLayout, FloatLayoutBuilder, Normalization};
pub use self::integer::{IntegerLayout, IntegerLayoutBuilder};
pub use self::string::StringPadding;

enum EnumMembers<'a> {
    Bool,
    Enum(&'a [EnumMember]),
}

const BOOL_MEMBER_NAMES: &[&str] = &["FALSE", "TRUE"];

impl EnumMembers<'_> {
    /// Checks the fixed bool names or scans the enum member slice.
    fn contains_name(&self, name: &str) -> bool {
        match self {
            Self::Bool => BOOL_MEMBER_NAMES.contains(&name),
            Self::Enum(members) => members.iter().any(|member| member.name == name),
        }
    }

    /// Collects source names that the destination member set cannot resolve.
    fn missing_from(&self, dst: &Self) -> Vec<String> {
        match self {
            Self::Bool => BOOL_MEMBER_NAMES
                .iter()
                .filter(|name| !dst.contains_name(name))
                .map(|name| name.to_string())
                .collect(),
            Self::Enum(members) => members
                .iter()
                .filter(|member| !dst.contains_name(&member.name))
                .map(|member| member.name.to_owned())
                .collect(),
        }
    }
}

impl<'a> EnumMembers<'a> {
    /// Borrows enum members from descriptors, bool uses its normalized HDF5 enum names.
    fn from_descriptor(desc: &'a TypeDescriptor) -> Option<Self> {
        match desc {
            TypeDescriptor::Boolean => Some(Self::Bool),
            TypeDescriptor::Enum(enum_type) => Some(Self::Enum(&enum_type.members)),
            _ => None,
        }
    }
}

#[cfg(target_endian = "big")]
use crate::globals::{
    H5T_IEEE_F32BE, H5T_IEEE_F64BE, H5T_STD_I8BE, H5T_STD_I16BE, H5T_STD_I32BE, H5T_STD_I64BE,
    H5T_STD_U8BE, H5T_STD_U16BE, H5T_STD_U32BE, H5T_STD_U64BE,
};

#[cfg(target_endian = "little")]
use crate::globals::{
    H5T_IEEE_F32LE, H5T_IEEE_F64LE, H5T_STD_I8LE, H5T_STD_I16LE, H5T_STD_I32LE, H5T_STD_I64LE,
    H5T_STD_U8LE, H5T_STD_U16LE, H5T_STD_U32LE, H5T_STD_U64LE,
};

#[cfg(target_endian = "big")]
macro_rules! be_le {
    ($be:expr, $le:expr) => {
        h5try!(H5Tcopy(*$be))
    };
}

#[cfg(target_endian = "little")]
macro_rules! be_le {
    ($be:expr, $le:expr) => {
        h5try!(H5Tcopy(*$le))
    };
}

/// Represents the HDF5 datatype object.
#[repr(transparent)]
#[derive(Clone)]
pub struct Datatype(Handle);

impl ObjectClass for Datatype {
    const NAME: &'static str = "datatype";
    const VALID_TYPES: &'static [H5I_type_t] = &[H5I_DATATYPE];

    fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    fn handle(&self) -> &Handle {
        &self.0
    }

    fn short_repr(&self) -> Option<String> {
        let repr = match self.to_descriptor() {
            Ok(s) => s.to_string(),
            Err(e) => {
                // Fallback: show basic HDF5 info if descriptor conversion fails
                h5lock!({
                    let class = H5Tget_class(self.id());
                    let size = H5Tget_size(self.id());
                    format!("Invalid datatype: {e} <HDF5 id: {class:?} size: {size}>)")
                })
            }
        };
        Some(repr)
    }
}

impl Display for Datatype {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.short_repr().expect("short_repr is always implemented"))
    }
}

impl Debug for Datatype {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.debug_fmt(f)
    }
}

impl Deref for Datatype {
    type Target = Object;

    fn deref(&self) -> &Object {
        unsafe { self.transmute() }
    }
}

impl PartialEq for Datatype {
    fn eq(&self, other: &Self) -> bool {
        h5call!(H5Tequal(self.id(), other.id())).unwrap_or(0) == 1
    }
}

/// A level of possible conversion between two types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Conversion {
    /// No conversion.
    NoOp = 1, // TODO: rename to "None"?
    /// Functions employing compiler casting.
    Hard,
    /// Functions not employing compiler casting.
    Soft,
}

impl PartialEq<Conversion> for Option<Conversion> {
    fn eq(&self, _other: &Conversion) -> bool {
        false
    }
}

impl PartialOrd<Conversion> for Option<Conversion> {
    fn partial_cmp(&self, other: &Conversion) -> Option<Ordering> {
        self.map(|conv| conv.partial_cmp(other)).unwrap_or(Some(Ordering::Greater))
    }
}

impl Display for Conversion {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::NoOp => "no-op",
            Self::Hard => "hard",
            Self::Soft => "soft",
        })
    }
}

impl Default for Conversion {
    fn default() -> Self {
        Self::NoOp
    }
}

/// The byte order of a datatype.
#[derive(Copy, Debug, Clone, PartialEq, Eq)]
pub enum ByteOrder {
    /// Little endian.
    LittleEndian,
    /// Big endian.
    BigEndian,
    /// VAX mixed endian.
    Vax,
    /// Compound type with mixed member orders.
    Mixed,
    /// No particular order.
    None,
}

#[cfg(feature = "1.8.6")]
impl From<H5T_order_t> for ByteOrder {
    fn from(order: H5T_order_t) -> Self {
        match order {
            H5T_order_t::H5T_ORDER_LE => Self::LittleEndian,
            H5T_order_t::H5T_ORDER_BE => Self::BigEndian,
            H5T_order_t::H5T_ORDER_VAX => Self::Vax,
            H5T_order_t::H5T_ORDER_MIXED => Self::Mixed,
            _ => Self::None,
        }
    }
}

#[cfg(not(feature = "1.8.6"))]
impl From<H5T_order_t> for ByteOrder {
    fn from(order: H5T_order_t) -> Self {
        match order {
            H5T_order_t::H5T_ORDER_LE => Self::LittleEndian,
            H5T_order_t::H5T_ORDER_BE => Self::BigEndian,
            H5T_order_t::H5T_ORDER_VAX => Self::Vax,
            _ => Self::None,
        }
    }
}

impl TryFrom<ByteOrder> for H5T_order_t {
    type Error = Error;

    fn try_from(order: ByteOrder) -> Result<Self> {
        Ok(match order {
            ByteOrder::LittleEndian => Self::H5T_ORDER_LE,
            ByteOrder::BigEndian => Self::H5T_ORDER_BE,
            ByteOrder::Vax => Self::H5T_ORDER_VAX,
            #[cfg(feature = "1.8.6")]
            ByteOrder::Mixed => Self::H5T_ORDER_MIXED,
            #[cfg(not(feature = "1.8.6"))]
            ByteOrder::Mixed => fail!("Mixed byte order requires HDF5 1.8.6 or later"),
            ByteOrder::None => Self::H5T_ORDER_NONE,
        })
    }
}

/// The padding of bits outside a datatype's significant-bit range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    /// Sets padding bits to zero.
    Zero,
    /// Sets padding bits to one.
    One,
    /// Leaves padding bits unchanged in the conversion's background buffer.
    Background,
}

impl From<Padding> for H5T_pad_t {
    fn from(padding: Padding) -> Self {
        match padding {
            Padding::Zero => Self::H5T_PAD_ZERO,
            Padding::One => Self::H5T_PAD_ONE,
            Padding::Background => Self::H5T_PAD_BACKGROUND,
        }
    }
}

impl TryFrom<H5T_pad_t> for Padding {
    type Error = Error;

    fn try_from(padding: H5T_pad_t) -> Result<Self> {
        match padding {
            H5T_pad_t::H5T_PAD_ZERO => Ok(Self::Zero),
            H5T_pad_t::H5T_PAD_ONE => Ok(Self::One),
            H5T_pad_t::H5T_PAD_BACKGROUND => Ok(Self::Background),
            _ => fail!("Invalid datatype padding"),
        }
    }
}

impl Datatype {
    /// Get the total size of the datatype in bytes.
    #[allow(clippy::unnecessary_cast)]
    pub fn size(&self) -> usize {
        h5lock!(H5Tget_size(self.id())) as usize
    }

    /// Get the byte order of the datatype.
    pub fn byte_order(&self) -> ByteOrder {
        h5lock!(H5Tget_order(self.id())).into()
    }

    /// Returns a copy of this datatype with the specified byte order.
    ///
    /// # Errors
    ///
    /// Returns an error if the datatype cannot be copied or HDF5 does not support
    /// the requested byte order for the datatype.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_metno::{Datatype, datatype::ByteOrder};
    ///
    /// let original = Datatype::from_type::<u32>()?;
    /// let big_endian = original.with_byte_order(ByteOrder::BigEndian)?;
    ///
    /// assert_eq!(big_endian.byte_order(), ByteOrder::BigEndian);
    /// # Ok::<(), hdf5_metno::Error>(())
    /// ```
    pub fn with_byte_order(&self, order: ByteOrder) -> Result<Self> {
        let order = order.try_into()?;
        h5lock!({
            let datatype = Self::from_id(h5try!(H5Tcopy(self.id())))?;
            h5try!(H5Tset_order(datatype.id(), order));
            Ok(datatype)
        })
    }

    /// Returns the base datatype of this array, enum, or variable-length sequence
    /// datatype.
    ///
    /// The base keeps its full representation, including properties that
    /// [`to_descriptor`](Self::to_descriptor) cannot represent. The returned
    /// datatype is an independent copy, so this datatype is left unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if this is not an array, enum, or variable-length sequence
    /// datatype, or HDF5 cannot copy the base.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_metno::{Datatype, types::{IntSize, TypeDescriptor, VarLenArray}};
    ///
    /// let sequence = Datatype::from_type::<VarLenArray<u16>>()?;
    ///
    /// let base = sequence.base()?;
    /// assert_eq!(base.to_descriptor()?, TypeDescriptor::Unsigned(IntSize::U2));
    /// # Ok::<(), hdf5_metno::Error>(())
    /// ```
    pub fn base(&self) -> Result<Self> {
        h5lock!({
            let class = H5Tget_class(self.id());
            h5try!(class as i32);
            ensure!(
                matches!(
                    class,
                    H5T_class_t::H5T_ARRAY | H5T_class_t::H5T_ENUM | H5T_class_t::H5T_VLEN
                ),
                "Expected an array, enum, or variable-length datatype"
            );
            Self::from_id(h5try!(H5Tget_super(self.id())))
        })
    }

    /// Whether this datatype is a committed datatype stored in a file.
    pub fn is_committed(&self) -> bool {
        h5call!(H5Tcommitted(self.id())).unwrap_or(0) > 0
    }

    /// Returns the conversion function level from `self` to `dst`, if one exists.
    pub fn conv_path<D>(&self, dst: D) -> Option<Conversion>
    where
        D: Borrow<Self>,
    {
        let dst = dst.borrow();
        let mut cdata = H5T_cdata_t::default();
        h5lock!({
            let noop = H5Tfind(*H5T_NATIVE_INT, *H5T_NATIVE_INT, &mut addr_of_mut!(cdata));
            #[allow(unpredictable_function_pointer_comparisons)]
            if H5Tfind(self.id(), dst.id(), &mut addr_of_mut!(cdata)) == noop {
                Some(Conversion::NoOp)
            } else {
                match H5Tcompiler_conv(self.id(), dst.id()) {
                    0 => Some(Conversion::Soft),
                    r if r > 0 => Some(Conversion::Hard),
                    _ => None,
                }
            }
        })
    }

    /// Returns the conversion function level from `self` to a concrete type, if one exists.
    pub fn conv_to<T: H5Type>(&self) -> Option<Conversion> {
        Self::from_type::<T>().ok().and_then(|dtype| self.conv_path(dtype))
    }

    /// Returns the conversion function level from a concrete type to `self`, if one exists.
    pub fn conv_from<T: H5Type>(&self) -> Option<Conversion> {
        Self::from_type::<T>().ok().and_then(|dtype| dtype.conv_path(self))
    }

    /// Returns `true` if `self` represents a concrete type.
    pub fn is<T: H5Type>(&self) -> bool {
        Self::from_type::<T>().ok().map_or(false, |dtype| &dtype == self)
    }

    pub(crate) fn ensure_convertible(&self, dst: &Self, required: Conversion) -> Result<()> {
        if let Some(conv) = self.conv_path(dst) {
            ensure!(
                conv <= required,
                "Cannot convert from {self} to {dst}, required conversion {required}; available: {conv}",
            );
            if self.contains_enum()? || dst.contains_enum()? {
                Self::ensure_enum_members_convertible(
                    &self.to_descriptor()?,
                    &dst.to_descriptor()?,
                    "datatype",
                )?;
            }
            Ok(())
        } else {
            fail!("no conversion paths found from '{self:#?}' to '{dst:#?}'",)
        }
    }

    /// Uses HDF5 class detection to avoid descriptor conversion for non-enum datatypes.
    fn contains_enum(&self) -> Result<bool> {
        Ok(h5call!(H5Tdetect_class(self.id(), H5T_class_t::H5T_ENUM))? > 0)
    }

    /// Compares enum leaves directly, otherwise follows matching nested descriptors.
    fn ensure_enum_members_convertible(
        src: &TypeDescriptor, dst: &TypeDescriptor, path: &str,
    ) -> Result<()> {
        if let Some((src_members, dst_members)) = Self::enum_member_sets(src, dst) {
            Self::ensure_enum_member_names_present(&src_members, &dst_members, path)
        } else {
            Self::ensure_nested_enum_members_convertible(src, dst, path)
        }
    }

    /// Treats bool as the HDF5 FALSE/TRUE enum when both descriptors are enum-like.
    fn enum_member_sets<'a>(
        src: &'a TypeDescriptor, dst: &'a TypeDescriptor,
    ) -> Option<(EnumMembers<'a>, EnumMembers<'a>)> {
        Some((EnumMembers::from_descriptor(src)?, EnumMembers::from_descriptor(dst)?))
    }

    /// Fails when a source enum name is absent from the destination enum.
    fn ensure_enum_member_names_present(
        src_members: &EnumMembers<'_>, dst_members: &EnumMembers<'_>, path: &str,
    ) -> Result<()> {
        let missing = src_members.missing_from(dst_members);
        ensure!(
            missing.is_empty(),
            "Cannot convert enum at {path}: destination is missing source member{pluralize}: {}",
            missing.join(", "),
            pluralize = if missing.len() == 1 { "" } else { "s" }
        );
        Ok(())
    }

    /// Descends through matching compound fields and array element descriptors.
    fn ensure_nested_enum_members_convertible(
        src: &TypeDescriptor, dst: &TypeDescriptor, path: &str,
    ) -> Result<()> {
        match (src, dst) {
            (TypeDescriptor::Compound(src_type), TypeDescriptor::Compound(dst_type)) => {
                for &CompoundField { ref name, ref ty, offset: _, index: _ } in &src_type.fields {
                    if let Some(dst_field) =
                        dst_type.fields.iter().find(|dst_field| dst_field.name == *name)
                    {
                        let field_path = format!("{path}.{name}");
                        Self::ensure_enum_members_convertible(&ty, &dst_field.ty, &field_path)?;
                    }
                }
            }
            (TypeDescriptor::FixedArray(src_type, _), TypeDescriptor::FixedArray(dst_type, _))
            | (TypeDescriptor::VarLenArray(src_type), TypeDescriptor::VarLenArray(dst_type)) => {
                Self::ensure_enum_members_convertible(src_type, dst_type, path)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Returns a type descriptor for the datatype.
    pub fn to_descriptor(&self) -> Result<TypeDescriptor> {
        use hdf5_types::TypeDescriptor as TD;

        h5lock!({
            let id = self.id();
            #[allow(clippy::unnecessary_cast)]
            let size = H5Tget_size(id) as usize;
            match H5Tget_class(id) {
                H5T_class_t::H5T_INTEGER => {
                    let signed = match H5Tget_sign(id) {
                        H5T_sign_t::H5T_SGN_NONE => false,
                        H5T_sign_t::H5T_SGN_2 => true,
                        _ => return Err("Invalid sign of integer datatype".into()),
                    };
                    let size = IntSize::from_int(size).ok_or("Invalid size of integer datatype")?;
                    Ok(if signed { TD::Integer(size) } else { TD::Unsigned(size) })
                }
                H5T_class_t::H5T_FLOAT => {
                    let size = FloatSize::from_int(size).ok_or("Invalid size of float datatype")?;
                    Ok(TD::Float(size))
                }
                H5T_class_t::H5T_ENUM => {
                    // Only enum widths up to 8 bytes are supported by us
                    // as we cast to u64 but arbitrary widths are supported in hdf5-c
                    IntSize::from_int(size).ok_or("Invalid size of integer datatype")?;
                    type IntMax = u64;
                    assert!(
                        size <= std::mem::size_of::<IntMax>(),
                        "Internal enum type width must be increased to support larger enums"
                    );
                    let nmembers = h5try!(H5Tget_nmembers(id));
                    let mut members: Vec<EnumMember> = Vec::with_capacity(nmembers as usize);
                    for idx in 0..nmembers as _ {
                        let mut value: IntMax = 0;
                        h5try!(H5Tget_member_value(id, idx, addr_of_mut!(value).cast()));
                        let name = H5Tget_member_name(id, idx);
                        if name.is_null() {
                            return Err(Error::query().unwrap_or_else(|error| error));
                        }
                        members.push(EnumMember { name: string_from_cstr(name), value });
                        h5_free_memory(name.cast());
                    }
                    let base_dt = Self::from_id(H5Tget_super(id))?;
                    let (size, signed) = match base_dt.to_descriptor()? {
                        TD::Integer(size) => Ok((size, true)),
                        TD::Unsigned(size) => Ok((size, false)),
                        _ => Err("Invalid base type for enum datatype"),
                    }?;
                    let bool_members = [
                        EnumMember { name: "FALSE".to_owned(), value: 0 },
                        EnumMember { name: "TRUE".to_owned(), value: 1 },
                    ];
                    if size == IntSize::U1 && members == bool_members {
                        Ok(TD::Boolean)
                    } else {
                        Ok(TD::Enum(EnumType { size, signed, members }))
                    }
                }
                H5T_class_t::H5T_COMPOUND => {
                    let mut fields: Vec<CompoundField> = Vec::new();
                    for idx in 0..h5try!(H5Tget_nmembers(id)) as _ {
                        let name = H5Tget_member_name(id, idx);
                        let offset = H5Tget_member_offset(id, idx);
                        let ty = Self::from_id(h5try!(H5Tget_member_type(id, idx)))?;
                        fields.push(CompoundField {
                            name: string_from_cstr(name),
                            ty: ty.to_descriptor()?,
                            offset: offset as _,
                            index: idx as _,
                        });
                        h5_free_memory(name.cast());
                    }
                    Ok(TD::Compound(CompoundType { fields, size }))
                }
                H5T_class_t::H5T_ARRAY => {
                    let base_dt = Self::from_id(H5Tget_super(id))?;
                    let ndims = h5try!(H5Tget_array_ndims(id));
                    if ndims == 1 {
                        let mut len: hsize_t = 0;
                        h5try!(H5Tget_array_dims2(id, addr_of_mut!(len)));
                        Ok(TD::FixedArray(Box::new(base_dt.to_descriptor()?), len as _))
                    } else {
                        Err("Multi-dimensional array datatypes are not supported".into())
                    }
                }
                H5T_class_t::H5T_STRING => {
                    let is_variable = h5try!(H5Tis_variable_str(id)) == 1;
                    let encoding = h5lock!(H5Tget_cset(id));
                    match (is_variable, encoding) {
                        (false, H5T_cset_t::H5T_CSET_ASCII) => Ok(TD::FixedAscii(size)),
                        (false, H5T_cset_t::H5T_CSET_UTF8) => Ok(TD::FixedUnicode(size)),
                        (true, H5T_cset_t::H5T_CSET_ASCII) => Ok(TD::VarLenAscii),
                        (true, H5T_cset_t::H5T_CSET_UTF8) => Ok(TD::VarLenUnicode),
                        _ => Err("Invalid encoding for string datatype".into()),
                    }
                }
                H5T_class_t::H5T_VLEN => {
                    let base_dt = Self::from_id(H5Tget_super(id))?;
                    Ok(TD::VarLenArray(Box::new(base_dt.to_descriptor()?)))
                }
                H5T_class_t::H5T_REFERENCE => {
                    #[cfg(feature = "1.12.0")]
                    if h5try!(H5Tequal(id, *crate::globals::H5T_STD_REF)) > 0 {
                        return Ok(TD::Reference(hdf5_types::Reference::Std));
                    }
                    if h5try!(H5Tequal(id, *crate::globals::H5T_STD_REF_OBJ)) > 0 {
                        Ok(TD::Reference(hdf5_types::Reference::Object))
                    } else if h5try!(H5Tequal(id, *crate::globals::H5T_STD_REF_DSETREG)) > 0 {
                        Ok(TD::Reference(hdf5_types::Reference::Region))
                    } else {
                        Err("Unsupported reference datatype".into())
                    }
                }
                _ => Err("Unsupported datatype class".into()),
            }
        })
    }

    /// Creates an opaque datatype with the specified size in bytes.
    ///
    /// An opaque datatype stores uninterpreted bytes. It has a distinct HDF5
    /// datatype class from an array of bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if `size` is zero or HDF5 cannot create the datatype.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_metno::Datatype;
    ///
    /// let datatype = Datatype::opaque(16)?;
    /// assert_eq!(datatype.size(), 16);
    /// # Ok::<(), hdf5_metno::Error>(())
    /// ```
    pub fn opaque(size: usize) -> Result<Self> {
        ensure!(size > 0, "Opaque datatype size must be positive");
        h5lock!(Self::from_id(h5try!(H5Tcreate(H5T_class_t::H5T_OPAQUE, size))))
    }

    /// Creates a variable-length sequence datatype with the specified base datatype.
    ///
    /// The sequence stores a copy of `base`, so the base keeps its full
    /// representation, including properties that [`to_descriptor`](Self::to_descriptor)
    /// cannot represent. `base` is left unchanged and does not need to outlive
    /// the sequence.
    ///
    /// # Errors
    ///
    /// Returns an error if HDF5 cannot create the datatype.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_metno::{Datatype, types::{IntSize, TypeDescriptor}};
    ///
    /// let base = Datatype::from_type::<u16>()?;
    /// let sequence = Datatype::vlen(&base)?;
    ///
    /// let element = TypeDescriptor::Unsigned(IntSize::U2);
    /// assert_eq!(sequence.to_descriptor()?, TypeDescriptor::VarLenArray(Box::new(element)));
    /// # Ok::<(), hdf5_metno::Error>(())
    /// ```
    pub fn vlen(base: &Self) -> Result<Self> {
        h5lock!(Self::from_id(h5try!(H5Tvlen_create(base.id()))))
    }

    /// Creates a datatype from a concrete type.
    pub fn from_type<T: H5Type>() -> Result<Self> {
        Self::from_descriptor(&<T as H5Type>::type_descriptor())
    }

    /// Creates a datatype from a type descriptor.
    pub fn from_descriptor(desc: &TypeDescriptor) -> Result<Self> {
        use hdf5_types::TypeDescriptor as TD;

        unsafe fn string_type(size: Option<usize>, encoding: H5T_cset_t) -> Result<hid_t> {
            let string_id = h5try!(H5Tcopy(*H5T_C_S1));
            let padding = if size.is_none() {
                H5T_str_t::H5T_STR_NULLTERM
            } else {
                H5T_str_t::H5T_STR_NULLPAD
            };
            let size = size.unwrap_or(H5T_VARIABLE);
            h5try!(H5Tset_cset(string_id, encoding));
            h5try!(H5Tset_strpad(string_id, padding));
            h5try!(H5Tset_size(string_id, size));
            Ok(string_id)
        }

        #[cfg(feature = "f16")]
        unsafe fn f16_type() -> Result<hid_t> {
            use hdf5_sys::h5t::{H5Tset_ebias, H5Tset_fields};
            let f16_id = be_le!(H5T_IEEE_F32BE, H5T_IEEE_F32LE);
            h5try!(H5Tset_fields(f16_id, 15, 10, 5, 0, 10)); // cf. h5py/h5py#339
            h5try!(H5Tset_size(f16_id, 2));
            h5try!(H5Tset_ebias(f16_id, 15));
            Ok(f16_id)
        }

        let datatype_id: Result<_> = h5lock!({
            match *desc {
                TD::Integer(size) => Ok(match size {
                    IntSize::U1 => be_le!(H5T_STD_I8BE, H5T_STD_I8LE),
                    IntSize::U2 => be_le!(H5T_STD_I16BE, H5T_STD_I16LE),
                    IntSize::U4 => be_le!(H5T_STD_I32BE, H5T_STD_I32LE),
                    IntSize::U8 => be_le!(H5T_STD_I64BE, H5T_STD_I64LE),
                }),
                TD::Unsigned(size) => Ok(match size {
                    IntSize::U1 => be_le!(H5T_STD_U8BE, H5T_STD_U8LE),
                    IntSize::U2 => be_le!(H5T_STD_U16BE, H5T_STD_U16LE),
                    IntSize::U4 => be_le!(H5T_STD_U32BE, H5T_STD_U32LE),
                    IntSize::U8 => be_le!(H5T_STD_U64BE, H5T_STD_U64LE),
                }),
                TD::Float(size) => Ok(match size {
                    #[cfg(feature = "f16")]
                    FloatSize::U2 => f16_type()?,
                    FloatSize::U4 => be_le!(H5T_IEEE_F32BE, H5T_IEEE_F32LE),
                    FloatSize::U8 => be_le!(H5T_IEEE_F64BE, H5T_IEEE_F64LE),
                }),
                TD::Boolean => {
                    let bool_id = h5try!(H5Tenum_create(*H5T_NATIVE_INT8));
                    let zero = 0_i8;
                    h5try!(H5Tenum_insert(
                        bool_id,
                        b"FALSE\0".as_ptr().cast(),
                        addr_of!(zero).cast(),
                    ));
                    let one = 1_i8;
                    h5try!(H5Tenum_insert(
                        bool_id,
                        b"TRUE\0".as_ptr().cast(),
                        addr_of!(one).cast(),
                    ));
                    Ok(bool_id)
                }
                TD::Enum(ref enum_type) => {
                    let base = Self::from_descriptor(&enum_type.base_type())?;
                    let enum_id = h5try!(H5Tenum_create(base.id()));
                    for member in &enum_type.members {
                        let name = to_cstring(member.name.as_ref())?;
                        h5try!(H5Tenum_insert(
                            enum_id,
                            name.as_ptr(),
                            addr_of!(member.value).cast()
                        ));
                    }
                    Ok(enum_id)
                }
                TD::Compound(ref compound_type) => {
                    let compound_id = h5try!(H5Tcreate(H5T_class_t::H5T_COMPOUND, 1));
                    for field in &compound_type.fields {
                        let name = to_cstring(field.name.as_ref())?;
                        let field_dt = Self::from_descriptor(&field.ty)?;
                        h5try!(H5Tset_size(compound_id, field.offset + field.ty.size()));
                        h5try!(H5Tinsert(compound_id, name.as_ptr(), field.offset, field_dt.id()));
                    }
                    h5try!(H5Tset_size(compound_id, compound_type.size));
                    Ok(compound_id)
                }
                TD::FixedArray(ref ty, len) => {
                    let elem_dt = Self::from_descriptor(ty)?;
                    let dims = len as hsize_t;
                    Ok(h5try!(H5Tarray_create2(elem_dt.id(), 1, addr_of!(dims))))
                }
                TD::FixedAscii(size) => string_type(Some(size), H5T_cset_t::H5T_CSET_ASCII),
                TD::FixedUnicode(size) => string_type(Some(size), H5T_cset_t::H5T_CSET_UTF8),
                TD::VarLenArray(ref ty) => {
                    let elem_dt = Self::from_descriptor(ty)?;
                    Ok(h5try!(H5Tvlen_create(elem_dt.id())))
                }
                TD::VarLenAscii => string_type(None, H5T_cset_t::H5T_CSET_ASCII),
                TD::VarLenUnicode => string_type(None, H5T_cset_t::H5T_CSET_UTF8),
                #[cfg(feature = "1.12.0")]
                TD::Reference(hdf5_types::Reference::Std) => {
                    Ok(h5try!(H5Tcopy(*crate::globals::H5T_STD_REF)))
                }
                TD::Reference(hdf5_types::Reference::Object) => {
                    Ok(h5try!(H5Tcopy(*crate::globals::H5T_STD_REF_OBJ)))
                }
                TD::Reference(hdf5_types::Reference::Region) => {
                    Ok(h5try!(H5Tcopy(*crate::globals::H5T_STD_REF_DSETREG)))
                }
            }
        });

        Self::from_id(datatype_id?)
    }
}

/// NOTE: tests of public functions are in hdf5/tests/test_datatype.rs
#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_types::{FixedAscii, FixedUnicode};
    use pretty_assertions::assert_str_eq;

    #[test]
    fn test_is_committed() {
        let transient = Datatype::from_type::<i32>().unwrap();
        assert!(!transient.is_committed());

        with_tmp_file(|file| {
            let committed = Datatype::from_type::<i32>().unwrap();
            file.commit_datatype("committed", &committed).unwrap();
            assert!(committed.is_committed());
            assert!(
                file.committed_datatypes()
                    .unwrap()
                    .iter()
                    .all(|ct| ct.as_datatype().is_committed())
            );
        });
    }

    #[test]
    fn test_to_descriptor_enum_wide_base() {
        use hdf5_sys::h5t::H5Tenum_insert;

        // Create enum with unsupported integer width (too wide)
        const SIZE: usize = 32;
        let base = Datatype::from_type::<u8>().unwrap();
        let (base, dtype) = h5lock!({
            let base = Datatype::from_id(H5Tcopy(base.id())).unwrap();
            assert!(H5Tset_size(base.id(), SIZE) >= 0);
            let dtype = Datatype::from_id(H5Tenum_create(base.id())).unwrap();
            let value = [0x41_u8; SIZE];
            assert!(H5Tenum_insert(dtype.id(), c"A".as_ptr(), value.as_ptr().cast()) >= 0);
            (base, dtype)
        });
        assert_eq!(base.size(), SIZE);
        assert_eq!(dtype.size(), SIZE);
        assert_eq!(
            dtype.to_descriptor().unwrap_err().to_string(),
            "Invalid size of integer datatype"
        );

        with_tmp_file(|file| {
            let ds = file.new_dataset_builder().empty_as(&dtype).create("wide").unwrap();
            assert!(ds.dtype().unwrap().to_descriptor().is_err());
            assert!(ds.read_scalar::<bool>().is_err());
        });
    }

    #[test]
    fn test_ensure_convertible_fail_err_msg() {
        const SIZE: usize = 10;
        let src = Datatype::from_type::<FixedUnicode<SIZE>>().unwrap();
        let dst = Datatype::from_type::<FixedAscii<SIZE>>().unwrap();

        let err_msg = src.ensure_convertible(&dst, Conversion::NoOp).unwrap_err().to_string();

        assert_str_eq!(
            err_msg,
            "no conversion paths found from '<HDF5 datatype: unicode (len 10)>' to '<HDF5 datatype: string (len 10)>'"
        );
    }

    #[test]
    fn test_ensure_convertible_failed_required_conversion_hard_err_msg() {
        let src = Datatype::from_type::<u64>().unwrap();
        let dst = Datatype::from_type::<i64>().unwrap();

        let err_msg = src.ensure_convertible(&dst, Conversion::NoOp).unwrap_err().to_string();
        assert_str_eq!(
            err_msg,
            "Cannot convert from uint64 to int64, required conversion no-op; available: hard"
        );
    }
}
