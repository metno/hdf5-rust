//! Dynamically-typed values.

use std::error::Error as StdError;
use std::fmt::{self, Debug, Display};
use std::mem;
use std::ptr;
use std::slice;

use crate::h5type::{CompoundType, EnumType, FloatSize, H5Type, IntSize, TypeDescriptor, hvl_t};
use crate::string::{VarLenAscii, VarLenUnicode};

/// The error returned when a dynamically-typed value can not be constructed from a type
/// descriptor and a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DynValueError {
    /// The length of the buffer is not equal to the size of the type.
    SizeMismatch {
        /// The size of the type in bytes.
        expected: usize,
        /// The length of the buffer in bytes.
        actual: usize,
    },
    /// The type descriptor is not consistent: a field of a compound type does not fit within
    /// the size of the compound type, or the size of the type does not fit in a `usize`.
    InvalidLayout,
    /// The type is, or contains, a variable-length type (`VarLenArray`, `VarLenAscii` or
    /// `VarLenUnicode`). A value of such a type holds a pointer, which can not be validated
    /// and is therefore not accepted from a byte buffer by the safe constructors; see
    /// [`DynValue::new_unchecked_pointers`].
    VarLenType,
    /// The type is, or contains, a reference, which is not supported by dynamic values.
    UnsupportedReference,
    /// Memory for a copy of variable-length data could not be allocated. No constructor
    /// returns this; it is the reason given when cloning an [`OwnedDynValue`] panics.
    AllocationFailed,
}

impl StdError for DynValueError {}

impl Display for DynValueError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::SizeMismatch { expected, actual } => write!(
                f,
                "dyn value error: buffer of {actual} bytes does not match type of {expected} bytes"
            ),
            Self::InvalidLayout => write!(f, "dyn value error: inconsistent type descriptor"),
            Self::VarLenType => {
                write!(f, "dyn value error: variable-length types can not be read from bytes")
            }
            Self::UnsupportedReference => {
                write!(f, "dyn value error: references are not supported")
            }
            Self::AllocationFailed => {
                write!(f, "dyn value error: unable to allocate memory for variable-length data")
            }
        }
    }
}

fn check_len(expected: usize, actual: usize) -> Result<(), DynValueError> {
    if expected == actual { Ok(()) } else { Err(DynValueError::SizeMismatch { expected, actual }) }
}

fn read_raw<T: Copy>(buf: &[u8]) -> Result<T, DynValueError> {
    check_len(mem::size_of::<T>(), buf.len())?;
    // SAFETY: `buf` is valid for reads of `size_of::<T>()` bytes (checked above), and an
    // unaligned read does not require anything of the alignment of an arbitrary byte slice.
    Ok(unsafe { buf.as_ptr().cast::<T>().read_unaligned() })
}

fn write_raw<T: Copy>(out: &mut [u8], value: T) -> Result<(), DynValueError> {
    check_len(mem::size_of::<T>(), out.len())?;
    // SAFETY: `out` is valid for writes of `size_of::<T>()` bytes (checked above), and an
    // unaligned write does not require anything of the alignment of an arbitrary byte slice.
    unsafe { out.as_mut_ptr().cast::<T>().write_unaligned(value) };
    Ok(())
}

/// Whether the pointers of variable-length types are accepted when validating a type.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pointers {
    /// The buffer is known to hold a live value, so the pointers stored in it can be followed.
    Trusted,
    /// The buffer holds arbitrary bytes, so types which store a pointer are rejected.
    Rejected,
}

/// Validates the layout of a type at all nesting levels, and returns its size in bytes.
///
/// For a type accepted by this function, slicing a buffer of the returned size by the offsets
/// and sizes of the nested types never goes out of bounds, and `tp.size()` does not overflow.
fn checked_size(tp: &TypeDescriptor, pointers: Pointers) -> Result<usize, DynValueError> {
    use TypeDescriptor::*;
    match tp {
        Compound(tp) => checked_compound_size(tp, pointers),
        FixedArray(tp, len) => {
            checked_size(tp, pointers)?.checked_mul(*len).ok_or(DynValueError::InvalidLayout)
        }
        VarLenArray(_) | VarLenAscii | VarLenUnicode if pointers == Pointers::Rejected => {
            Err(DynValueError::VarLenType)
        }
        VarLenArray(elem) => {
            // the elements live behind the pointer, but are sliced by this layout as well
            checked_size(elem, pointers)?;
            Ok(tp.size())
        }
        Reference(_) => Err(DynValueError::UnsupportedReference),
        Integer(_) | Unsigned(_) | Float(_) | Boolean | Enum(_) | FixedAscii(_)
        | FixedUnicode(_) | VarLenAscii | VarLenUnicode => Ok(tp.size()),
    }
}

fn checked_compound_size(tp: &CompoundType, pointers: Pointers) -> Result<usize, DynValueError> {
    for field in &tp.fields {
        let size = checked_size(&field.ty, pointers)?;
        match field.offset.checked_add(size) {
            Some(end) if end <= tp.size => (),
            _ => return Err(DynValueError::InvalidLayout),
        }
    }
    Ok(tp.size)
}

/// The message of the panic when a value which was validated on construction turns out not to
/// match its type descriptor after all, which would be a bug in this module.
const VALIDATED: &str = "the layout of a dynamic value is validated when it is constructed";

/// Allocates `len` bytes with the allocator of this crate and copies `src` to the start of
/// them.
///
/// `len` must not be zero: an allocation of no bytes may yield a null pointer, which could
/// not be told from a failure. Callers handle empty data without allocating.
///
/// The caller owns the returned allocation, which is to be freed with `crate::free`.
fn malloc_copy(src: &[u8], len: usize) -> Result<*mut u8, DynValueError> {
    if len == 0 || len < src.len() {
        return Err(DynValueError::InvalidLayout);
    }
    // SAFETY: allocating has no requirements.
    let dst = unsafe { crate::malloc(len) }.cast::<u8>();
    if dst.is_null() {
        return Err(DynValueError::AllocationFailed);
    }
    // SAFETY: `dst` is non-null and valid for writes of `len >= src.len()` bytes, and a new
    // allocation can not overlap `src`.
    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    Ok(dst)
}

/// Frees the variable-length data which a dynamic value refers to.
trait DynDrop {
    /// Frees the memory behind every pointer stored in the buffer of this value, at all
    /// nesting levels. The buffer itself is neither freed nor modified, so the pointers in it
    /// are dangling afterwards.
    ///
    /// # Safety
    ///
    /// - The value must own the variable-length data it refers to, and that data must have
    ///   been allocated with the allocator of this crate (`crate::malloc`), which is the one
    ///   the HDF5 library uses for the data it returns.
    /// - This must be called at most once for a given buffer.
    /// - After the call, the buffer must not be interpreted as a value of its type again:
    ///   no other dynamic view of it may be used, and it must not be cloned or cast.
    unsafe fn dyn_drop(&mut self) {}
}

/// Makes a deep copy of a dynamic value.
trait DynClone {
    /// Turns `out` into a deep copy of this value: every pointer to variable-length data in
    /// `out` is replaced by a pointer to a new allocation holding a copy of that data, at
    /// all nesting levels.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of `out` does not match the size of this value.
    ///
    /// # Safety
    ///
    /// The call itself only performs writes which are checked against the length of `out`.
    /// Its result is however meant to become a value which owns its data, and which is
    /// eventually passed to [`DynDrop::dyn_drop`]. That is only sound if the caller upholds
    /// the following; otherwise the same allocation is freed twice, or a pointer which was
    /// never allocated is freed:
    ///
    /// - On entry, `out` must be a bitwise copy of the buffer of this value. A null pointer
    ///   is not written at all, and relies on `out` already holding it.
    /// - On `Err`, `out` may hold a mix of new pointers and pointers still shared with the
    ///   original. It must then be discarded as plain bytes, and never be treated as a
    ///   value which owns its data. This leaks the new allocations.
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError>;
}

/// A dynamically-typed integer.
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum DynInteger {
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
}

impl DynInteger {
    pub(self) fn read(buf: &[u8], signed: bool, size: IntSize) -> Result<Self, DynValueError> {
        Ok(match (signed, size) {
            (true, IntSize::U1) => Self::Int8(read_raw(buf)?),
            (true, IntSize::U2) => Self::Int16(read_raw(buf)?),
            (true, IntSize::U4) => Self::Int32(read_raw(buf)?),
            (true, IntSize::U8) => Self::Int64(read_raw(buf)?),
            (false, IntSize::U1) => Self::UInt8(read_raw(buf)?),
            (false, IntSize::U2) => Self::UInt16(read_raw(buf)?),
            (false, IntSize::U4) => Self::UInt32(read_raw(buf)?),
            (false, IntSize::U8) => Self::UInt64(read_raw(buf)?),
        })
    }

    pub(self) fn as_u64(self) -> u64 {
        match self {
            Self::Int8(x) => x as _,
            Self::Int16(x) => x as _,
            Self::Int32(x) => x as _,
            Self::Int64(x) => x as _,
            Self::UInt8(x) => x as _,
            Self::UInt16(x) => x as _,
            Self::UInt32(x) => x as _,
            Self::UInt64(x) => x as _,
        }
    }
}

impl DynClone for DynInteger {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        match self {
            Self::Int8(x) => write_raw(out, *x),
            Self::Int16(x) => write_raw(out, *x),
            Self::Int32(x) => write_raw(out, *x),
            Self::Int64(x) => write_raw(out, *x),
            Self::UInt8(x) => write_raw(out, *x),
            Self::UInt16(x) => write_raw(out, *x),
            Self::UInt32(x) => write_raw(out, *x),
            Self::UInt64(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynInteger {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Self::Int8(x) => Debug::fmt(&x, f),
            Self::Int16(x) => Debug::fmt(&x, f),
            Self::Int32(x) => Debug::fmt(&x, f),
            Self::Int64(x) => Debug::fmt(&x, f),
            Self::UInt8(x) => Debug::fmt(&x, f),
            Self::UInt16(x) => Debug::fmt(&x, f),
            Self::UInt32(x) => Debug::fmt(&x, f),
            Self::UInt64(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynInteger {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynInteger> for DynScalar {
    fn from(value: DynInteger) -> Self {
        Self::Integer(value)
    }
}

impl From<DynInteger> for DynValue<'_> {
    fn from(value: DynInteger) -> Self {
        DynScalar::Integer(value).into()
    }
}

/// A dynamically-typed floating-point value.
#[derive(Copy, Clone, PartialEq)]
pub enum DynFloat {
    #[cfg(feature = "f16")]
    Float16(::half::f16),
    Float32(f32),
    Float64(f64),
}

impl DynFloat {
    pub(self) fn read(buf: &[u8], size: FloatSize) -> Result<Self, DynValueError> {
        Ok(match size {
            #[cfg(feature = "f16")]
            FloatSize::U2 => Self::Float16(read_raw(buf)?),
            FloatSize::U4 => Self::Float32(read_raw(buf)?),
            FloatSize::U8 => Self::Float64(read_raw(buf)?),
        })
    }
}

impl DynClone for DynFloat {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        match self {
            #[cfg(feature = "f16")]
            Self::Float16(x) => write_raw(out, *x),
            Self::Float32(x) => write_raw(out, *x),
            Self::Float64(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynFloat {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            #[cfg(feature = "f16")]
            Self::Float16(x) => Debug::fmt(&x, f),
            Self::Float32(x) => Debug::fmt(&x, f),
            Self::Float64(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynFloat {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynFloat> for DynScalar {
    fn from(value: DynFloat) -> Self {
        Self::Float(value)
    }
}

impl From<DynFloat> for DynValue<'_> {
    fn from(value: DynFloat) -> Self {
        DynScalar::Float(value).into()
    }
}

/// A dynamically-typed scalar value.
#[derive(Copy, Clone, PartialEq)]
pub enum DynScalar {
    Integer(DynInteger),
    Float(DynFloat),
    Boolean(bool),
}

impl DynClone for DynScalar {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        // SAFETY: `out` is passed on as is, under the guarantees of the caller.
        match self {
            Self::Integer(x) => unsafe { x.dyn_clone(out) },
            Self::Float(x) => unsafe { x.dyn_clone(out) },
            Self::Boolean(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynScalar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Integer(x) => Debug::fmt(&x, f),
            Self::Float(x) => Debug::fmt(&x, f),
            Self::Boolean(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynScalar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynScalar> for DynValue<'static> {
    fn from(value: DynScalar) -> Self {
        DynValue::Scalar(value)
    }
}

/// A dynamically-typed enumeration value.
#[derive(Copy, Clone)]
pub struct DynEnum<'a> {
    tp: &'a EnumType,
    value: DynInteger,
}

impl<'a> DynEnum<'a> {
    pub fn new(tp: &'a EnumType, value: DynInteger) -> Self {
        Self { tp, value }
    }

    pub fn name(&self) -> Option<&str> {
        let value = self.value.as_u64();
        for member in &self.tp.members {
            if member.value == value {
                return Some(&member.name);
            }
        }
        None
    }
}

impl DynClone for DynEnum<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        // SAFETY: `out` is passed on as is, under the guarantees of the caller.
        unsafe { self.value.dyn_clone(out) }
    }
}

impl PartialEq for DynEnum<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Eq for DynEnum<'_> {}

impl Debug for DynEnum<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => Debug::fmt(&self.value, f),
        }
    }
}

impl Display for DynEnum<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynEnum<'a>> for DynValue<'a> {
    fn from(value: DynEnum<'a>) -> Self {
        DynValue::Enum(value)
    }
}

/// A dynamically-typed compound value.
pub struct DynCompound<'a> {
    tp: &'a CompoundType,
    buf: &'a [u8],
}

impl<'a> DynCompound<'a> {
    /// Constructs a new `DynCompound` from a `CompoundType` and a byte slice, which holds
    /// exactly one value of type `tp` in its in-memory representation.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of `buf` is not equal to the size of `tp`, if a field
    /// of `tp` (at any nesting level) does not fit within its compound type, or if `tp`
    /// contains a variable-length type or a reference; see [`DynValue::try_new`].
    pub fn try_new(tp: &'a CompoundType, buf: &'a [u8]) -> Result<Self, DynValueError> {
        check_len(checked_compound_size(tp, Pointers::Rejected)?, buf.len())?;
        Ok(Self { tp, buf })
    }

    /// Constructs a `DynCompound` without validating the fields of `tp`.
    ///
    /// # Safety
    ///
    /// See `DynValue::new_trusted`.
    unsafe fn new_trusted(tp: &'a CompoundType, buf: &'a [u8]) -> Result<Self, DynValueError> {
        check_len(tp.size, buf.len())?;
        Ok(Self { tp, buf })
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, DynValue<'a>)> {
        self.tp.fields.iter().map(move |field| {
            let buf = &self.buf[field.offset..(field.offset + field.ty.size())];
            // SAFETY: `self` was either built from a type without pointers, or from a buffer
            // whose pointers are valid, which then holds for each of its fields too.
            let value = unsafe { DynValue::new_trusted(&field.ty, buf) };
            (field.name.as_ref(), value.expect(VALIDATED))
        })
    }
}

impl DynDrop for DynCompound<'_> {
    unsafe fn dyn_drop(&mut self) {
        for (_, mut value) in self.iter() {
            // SAFETY: the caller guarantees that this value owns its data, which then holds
            // for each of its fields; every field is visited once.
            unsafe { value.dyn_drop() };
        }
    }
}

impl DynClone for DynCompound<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        check_len(self.tp.size, out.len())?;
        for (i, (_, mut value)) in self.iter().enumerate() {
            let field = &self.tp.fields[i];
            // SAFETY: `out` is a bitwise copy of `self.buf` (guaranteed by the caller), so
            // the bytes of this field in `out` are a bitwise copy of the bytes of `value`.
            // An error is passed on to the caller, who discards `out`.
            unsafe { value.dyn_clone(&mut out[field.offset..(field.offset + field.ty.size())]) }?;
        }
        Ok(())
    }
}

impl PartialEq for DynCompound<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (mut it1, mut it2) = (self.iter(), other.iter());
        loop {
            match (it1.next(), it2.next()) {
                (Some(v1), Some(v2)) => {
                    if v1 != v2 {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }
}

struct RawStr<'a>(&'a str);

impl Debug for RawStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Debug for DynCompound<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = f.debug_map();
        for (name, value) in self.iter() {
            b.entry(&RawStr(name), &value);
        }
        b.finish()
    }
}

impl Display for DynCompound<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynCompound<'a>> for DynValue<'a> {
    fn from(value: DynCompound<'a>) -> Self {
        DynValue::Compound(value)
    }
}

/// A dynamically-typed array.
pub struct DynArray<'a> {
    tp: &'a TypeDescriptor,
    buf: &'a [u8],
    len: Option<usize>,
}

impl<'a> DynArray<'a> {
    /// Constructs a new `DynArray` from the bytes of a fixed-size array of `len` elements of
    /// type `tp`.
    ///
    /// # Errors
    ///
    /// Returns an error if `len` is `None`: this denotes a variable-length array, which holds
    /// a pointer that can not be validated. A variable-length array can only be obtained from
    /// an [`OwnedDynValue`] or from [`DynValue::new_unchecked_pointers`].
    ///
    /// Also returns an error if the length of `buf` is not equal to `len` times the size of
    /// `tp`, if a field of a compound type in `tp` does not fit within that compound type, or
    /// if `tp` contains a variable-length type or a reference; see [`DynValue::try_new`].
    pub fn try_new(
        tp: &'a TypeDescriptor, buf: &'a [u8], len: Option<usize>,
    ) -> Result<Self, DynValueError> {
        let len = len.ok_or(DynValueError::VarLenType)?;
        let size = checked_size(tp, Pointers::Rejected)?;
        check_len(size.checked_mul(len).ok_or(DynValueError::InvalidLayout)?, buf.len())?;
        Ok(Self { tp, buf, len: Some(len) })
    }

    /// Constructs a `DynArray` without validating the element type `tp`; `buf` holds either
    /// the `len` elements of a fixed-size array, or the `hvl_t` of a variable-length array.
    ///
    /// # Safety
    ///
    /// See `DynValue::new_trusted`.
    unsafe fn new_trusted(
        tp: &'a TypeDescriptor, buf: &'a [u8], len: Option<usize>,
    ) -> Result<Self, DynValueError> {
        let expected = match len {
            Some(len) => tp.size().checked_mul(len).ok_or(DynValueError::InvalidLayout)?,
            None => mem::size_of::<hvl_t>(),
        };
        check_len(expected, buf.len())?;
        Ok(Self { tp, buf, len })
    }

    /// Returns the pointer and the length of a variable-length array.
    fn get_hvl(&self) -> Option<hvl_t> {
        match self.len {
            Some(_) => None,
            // the buffer has the size of `hvl_t`, as checked by `new_trusted()`
            None => read_raw::<hvl_t>(self.buf).ok(),
        }
    }

    /// Returns the bytes of the elements and the number of elements.
    fn get_elements(&self) -> (&[u8], usize) {
        if let Some(len) = self.len {
            // The elements are stored inline: never look beyond the borrowed buffer.
            return (self.buf, len);
        }
        let Some(hvl) = self.get_hvl() else { return (&[], 0) };
        let (ptr, len) = (hvl.ptr as *const u8, hvl.len);
        match len.checked_mul(self.tp.size()) {
            // SAFETY: only `new_trusted()` constructs a variable-length array, and its caller
            // guarantees that a non-null pointer is valid for reads of `len` elements.
            Some(nbytes) if !ptr.is_null() => (unsafe { slice::from_raw_parts(ptr, nbytes) }, len),
            _ => (&[], 0),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = DynValue<'_>> {
        let size = self.tp.size();
        let (buf, len) = self.get_elements();
        (0..len).map(move |i| {
            // SAFETY: `self` was either built from a type without pointers, or from a buffer
            // whose pointers are valid, which then holds for each of its elements too.
            let value =
                unsafe { DynValue::new_trusted(self.tp, &buf[(i * size)..((i + 1) * size)]) };
            value.expect(VALIDATED)
        })
    }
}

impl DynDrop for DynArray<'_> {
    unsafe fn dyn_drop(&mut self) {
        for mut value in self.iter() {
            // SAFETY: the caller guarantees that this value owns its data, which then holds
            // for each of its elements; every element is visited once.
            unsafe { value.dyn_drop() };
        }
        if let Some(hvl) = self.get_hvl() {
            if !hvl.ptr.is_null() {
                // SAFETY: the caller guarantees that the elements were allocated with the
                // allocator of this crate and are not used again; they were read for the
                // last time by the loop above.
                unsafe {
                    crate::free(hvl.ptr.cast());
                }
            }
        }
    }
}

impl DynClone for DynArray<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        let size = self.tp.size();
        let (buf, len) = self.get_elements();
        let out = if self.len.is_none() {
            // This check guards the unsafe write below.
            check_len(mem::size_of::<hvl_t>(), out.len())?;
            let Some(hvl) = self.get_hvl().filter(|hvl| !hvl.ptr.is_null()) else {
                return Ok(());
            };
            // `out` keeps the length of the original, so all of its elements must be copied.
            if hvl.len != len {
                return Err(DynValueError::InvalidLayout);
            }
            if buf.is_empty() {
                // There is nothing to copy, so nothing is allocated: an empty array is a
                // null pointer with a length of zero, as in `VarLenArray`.
                return write_raw(out, hvl_t { len: 0, ptr: ptr::null_mut() });
            }
            // Nothing has been written to `out` yet if this fails.
            let dst = malloc_copy(buf, buf.len())?;
            unsafe {
                // Alignment is always at least usize for pointers from `hdf5-c`
                let outptr = out.as_mut_ptr().cast::<hvl_t>();
                ptr::write(ptr::addr_of_mut!((*outptr).ptr), dst.cast());
                slice::from_raw_parts_mut(dst, buf.len())
            }
        } else {
            out
        };
        check_len(buf.len(), out.len())?;
        for (i, mut value) in self.iter().take(len).enumerate() {
            // SAFETY: the bytes of this element in `out` are a bitwise copy of the bytes
            // of `value`: for a fixed-size array as guaranteed by the caller, for a
            // variable-length array as copied into the new allocation above. An error is
            // passed on to the caller, who discards `out` and with it the new allocation.
            unsafe { value.dyn_clone(&mut out[(i * size)..((i + 1) * size)]) }?;
        }
        Ok(())
    }
}

impl PartialEq for DynArray<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (mut it1, mut it2) = (self.iter(), other.iter());
        loop {
            match (it1.next(), it2.next()) {
                (Some(v1), Some(v2)) => {
                    if v1 != v2 {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }
}

impl Debug for DynArray<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = f.debug_list();
        for value in self.iter() {
            b.entry(&value);
        }
        b.finish()
    }
}

impl Display for DynArray<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynArray<'a>> for DynValue<'a> {
    fn from(value: DynArray<'a>) -> Self {
        DynValue::Array(value)
    }
}

/// A fixed-length string with a dynamic encoding.
pub struct DynFixedString<'a> {
    buf: &'a [u8],
    unicode: bool,
}

impl<'a> DynFixedString<'a> {
    pub fn new(buf: &'a [u8], unicode: bool) -> Self {
        Self { buf, unicode }
    }

    pub fn raw_len(&self) -> usize {
        self.buf.iter().rev().skip_while(|&c| *c == 0).count()
    }

    pub fn get_buf(&self) -> &[u8] {
        &self.buf[..self.raw_len()]
    }
}

impl DynClone for DynFixedString<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        check_len(self.buf.len(), out.len())?;
        out.clone_from_slice(self.buf);
        Ok(())
    }
}

impl PartialEq for DynFixedString<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.unicode == other.unicode && self.get_buf() == other.get_buf()
    }
}

impl Eq for DynFixedString<'_> {}

impl Debug for DynFixedString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let s = unsafe { std::str::from_utf8_unchecked(self.get_buf()) };
        Debug::fmt(&s, f)
    }
}

impl Display for DynFixedString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynFixedString<'a>> for DynString<'a> {
    fn from(value: DynFixedString<'a>) -> Self {
        DynString::Fixed(value)
    }
}

impl<'a> From<DynFixedString<'a>> for DynValue<'a> {
    fn from(value: DynFixedString<'a>) -> Self {
        DynString::Fixed(value).into()
    }
}

/// A variable-length string with a dynamic encoding.
pub struct DynVarLenString<'a> {
    buf: &'a [u8],
    unicode: bool,
}

impl<'a> DynVarLenString<'a> {
    /// Constructs a `DynVarLenString` from a buffer which holds a pointer to a C string.
    ///
    /// There is no public constructor: the pointer can not be validated, so a variable-length
    /// string can only be obtained from an [`OwnedDynValue`] or from
    /// [`DynValue::new_unchecked_pointers`].
    ///
    /// # Safety
    ///
    /// See `DynValue::new_trusted`.
    unsafe fn new_trusted(buf: &'a [u8], unicode: bool) -> Result<Self, DynValueError> {
        // `as_ascii()` and `as_unicode()` reinterpret the buffer as a pointer-sized struct,
        // which is only in bounds if the buffer has exactly that size.
        check_len(mem::size_of::<*const u8>(), buf.len())?;
        Ok(Self { buf, unicode })
    }

    fn get_ptr(&self) -> *const u8 {
        if self.unicode { self.as_unicode().as_ptr() } else { self.as_ascii().as_ptr() }
    }

    fn raw_len(&self) -> usize {
        if self.unicode {
            self.as_unicode().as_bytes().len()
        } else {
            self.as_ascii().as_bytes().len()
        }
    }

    fn as_ascii(&self) -> &VarLenAscii {
        // Alignment is always at least usize for pointers from `hdf5-c`
        unsafe { &*(self.buf.as_ptr().cast::<VarLenAscii>()) }
    }

    fn as_unicode(&self) -> &VarLenUnicode {
        // Alignment is always at least usize for pointers from `hdf5-c`
        unsafe { &*(self.buf.as_ptr().cast::<VarLenUnicode>()) }
    }
}

impl DynDrop for DynVarLenString<'_> {
    unsafe fn dyn_drop(&mut self) {
        if !self.get_ptr().is_null() {
            // SAFETY: the caller guarantees that the string was allocated with the allocator
            // of this crate and is not used again.
            unsafe {
                crate::free(self.get_ptr() as *mut _);
            }
        }
    }
}

impl DynClone for DynVarLenString<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        // This check guards the unsafe write below.
        check_len(mem::size_of::<*const u8>(), out.len())?;
        if !self.get_ptr().is_null() {
            let raw_len = self.raw_len();
            // SAFETY: the pointer is not null, and valid for reads of the `raw_len` bytes
            // before the terminating nul byte (see `new_trusted()`).
            let bytes = unsafe { slice::from_raw_parts(self.get_ptr(), raw_len) };
            let len = raw_len.checked_add(1).ok_or(DynValueError::AllocationFailed)?;
            // Nothing has been written to `out` yet if this fails.
            let dst = malloc_copy(bytes, len)?;
            unsafe {
                dst.add(raw_len).write(0);
                // Alignment is always at least usize for pointers from `hdf5-c`
                let outptr = out.as_mut_ptr().cast::<*const u8>();
                ptr::write(outptr, dst.cast());
            }
        }
        Ok(())
    }
}

impl PartialEq for DynVarLenString<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self.unicode, other.unicode) {
            (true, true) => self.as_unicode() == other.as_unicode(),
            (false, false) => self.as_ascii() == other.as_ascii(),
            _ => false,
        }
    }
}

impl Eq for DynVarLenString<'_> {}

impl Debug for DynVarLenString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.unicode {
            Debug::fmt(&self.as_unicode(), f)
        } else {
            Debug::fmt(&self.as_ascii(), f)
        }
    }
}

impl Display for DynVarLenString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynVarLenString<'a>> for DynString<'a> {
    fn from(value: DynVarLenString<'a>) -> Self {
        DynString::VarLen(value)
    }
}

impl<'a> From<DynVarLenString<'a>> for DynValue<'a> {
    fn from(value: DynVarLenString<'a>) -> Self {
        DynString::VarLen(value).into()
    }
}

/// A dynamically-typed string.
#[derive(PartialEq, Eq)]
pub enum DynString<'a> {
    Fixed(DynFixedString<'a>),
    VarLen(DynVarLenString<'a>),
}

impl DynDrop for DynString<'_> {
    unsafe fn dyn_drop(&mut self) {
        if let DynString::VarLen(string) = self {
            // SAFETY: guaranteed by the caller.
            unsafe { string.dyn_drop() };
        }
    }
}

impl DynClone for DynString<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        // SAFETY: `out` is passed on as is, under the guarantees of the caller.
        match self {
            Self::Fixed(x) => unsafe { x.dyn_clone(out) },
            Self::VarLen(x) => unsafe { x.dyn_clone(out) },
        }
    }
}

impl Debug for DynString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Fixed(x) => Debug::fmt(&x, f),
            Self::VarLen(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynString<'a>> for DynValue<'a> {
    fn from(value: DynString<'a>) -> Self {
        DynValue::String(value)
    }
}

/// A borrowed value with dynamic type.
#[derive(PartialEq)]
pub enum DynValue<'a> {
    Scalar(DynScalar),
    Enum(DynEnum<'a>),
    Compound(DynCompound<'a>),
    Array(DynArray<'a>),
    String(DynString<'a>),
}

impl<'a> DynValue<'a> {
    /// Constructs a new `DynValue` from a `TypeDescriptor` and a byte slice, which holds
    /// exactly one value of type `tp` in its in-memory representation.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// - the length of `buf` is not equal to the size of `tp`
    ///   ([`DynValueError::SizeMismatch`]);
    /// - a field of a compound type (at any nesting level of `tp`) does not fit within that
    ///   compound type, or the size of `tp` overflows ([`DynValueError::InvalidLayout`]);
    /// - `tp` is, or contains at any nesting level, a `VarLenArray`, `VarLenAscii` or
    ///   `VarLenUnicode` ([`DynValueError::VarLenType`]). The representation of these types
    ///   holds a pointer which would be followed when the value is formatted, compared or
    ///   iterated over, and a pointer taken from a byte slice can not be validated. Use the
    ///   unsafe [`DynValue::new_unchecked_pointers`] for bytes whose pointers are known to be
    ///   valid, or move the value into an [`OwnedDynValue`] and call [`OwnedDynValue::get`];
    /// - `tp` is, or contains, a reference ([`DynValueError::UnsupportedReference`]).
    pub fn try_new(tp: &'a TypeDescriptor, buf: &'a [u8]) -> Result<Self, DynValueError> {
        check_len(checked_size(tp, Pointers::Rejected)?, buf.len())?;
        // SAFETY: the layout of `tp` has been validated at all nesting levels, `buf` has the
        // size of `tp`, and `tp` does not contain any type which stores a pointer.
        unsafe { Self::new_trusted(tp, buf) }
    }

    /// Constructs a new `DynValue` from a `TypeDescriptor` and a byte slice, which holds
    /// exactly one value of type `tp` in its in-memory representation, and which may contain
    /// variable-length data.
    ///
    /// This is the counterpart of [`DynValue::try_new`] for type descriptors which contain a
    /// `VarLenArray`, `VarLenAscii` or `VarLenUnicode`, e.g. to view the elements of a buffer
    /// which was filled in by the HDF5 library. The lengths and the layout are verified in
    /// the same way; only the pointers stored in `buf` are trusted. The returned value
    /// borrows the variable-length data and never frees it.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`DynValue::try_new`], except [`DynValueError::VarLenType`].
    ///
    /// # Safety
    ///
    /// The pointers stored in `buf` are followed when the value is formatted, compared or
    /// iterated over. For the lifetime `'a`, and at all nesting levels of `tp`, including the
    /// elements of variable-length arrays:
    ///
    /// - the pointer of every `VarLenAscii` and `VarLenUnicode` in `buf` must either be null,
    ///   or point to a nul-terminated string which is valid for reads up to and including the
    ///   terminating nul byte;
    /// - the pointer of every `VarLenArray` in `buf` must either be null, or be valid for
    ///   reads of as many elements as the length stored next to it;
    /// - the memory behind these pointers must not be modified or freed.
    ///
    /// This holds for data which has been read by the HDF5 library and has not been reclaimed
    /// yet, and for the bytes of a live value of a type whose `H5Type::type_descriptor()` is
    /// `tp`. It does not hold for arbitrary bytes. Nothing is required of a `tp` without
    /// variable-length types.
    pub unsafe fn new_unchecked_pointers(
        tp: &'a TypeDescriptor, buf: &'a [u8],
    ) -> Result<Self, DynValueError> {
        check_len(checked_size(tp, Pointers::Trusted)?, buf.len())?;
        // SAFETY: the validity of the pointers is guaranteed by the caller.
        unsafe { Self::new_trusted(tp, buf) }
    }

    /// Constructs a `DynValue` from a buffer whose pointers can be followed.
    ///
    /// Only the layout of the outermost type is checked here (and reported as an error).
    /// The nested values are constructed, and checked the same way, when they are accessed.
    ///
    /// # Safety
    ///
    /// For the lifetime `'a`, and at all nesting levels of `tp`, including the elements of
    /// variable-length arrays:
    ///
    /// - the pointer of every `VarLenAscii` and `VarLenUnicode` in `buf` must either be null,
    ///   or point to a nul-terminated string which is valid for reads up to and including the
    ///   terminating nul byte;
    /// - the pointer of every `VarLenArray` in `buf` must either be null, or be valid for
    ///   reads of as many elements as the length stored next to it;
    /// - the memory behind these pointers must not be modified or freed, other than by
    ///   `dyn_drop()` on this very value.
    ///
    /// Nothing is required of a `tp` without variable-length types.
    unsafe fn new_trusted(tp: &'a TypeDescriptor, buf: &'a [u8]) -> Result<Self, DynValueError> {
        use TypeDescriptor::*;

        // SAFETY (of the calls below): guaranteed by the caller.
        Ok(match tp {
            Integer(size) | Unsigned(size) => DynInteger::read(buf, true, *size)?.into(),
            Float(size) => DynFloat::read(buf, *size)?.into(),
            Boolean => DynScalar::Boolean(read_raw(buf)?).into(),
            Enum(tp) => DynEnum::new(tp, DynInteger::read(buf, tp.signed, tp.size)?).into(),
            Compound(tp) => unsafe { DynCompound::new_trusted(tp, buf) }?.into(),
            FixedArray(tp, n) => unsafe { DynArray::new_trusted(tp, buf, Some(*n)) }?.into(),
            VarLenArray(tp) => unsafe { DynArray::new_trusted(tp, buf, None) }?.into(),
            FixedAscii(n) | FixedUnicode(n) => {
                check_len(*n, buf.len())?;
                DynFixedString::new(buf, matches!(tp, FixedUnicode(_))).into()
            }
            VarLenAscii => unsafe { DynVarLenString::new_trusted(buf, false) }?.into(),
            VarLenUnicode => unsafe { DynVarLenString::new_trusted(buf, true) }?.into(),
            Reference(_) => return Err(DynValueError::UnsupportedReference),
        })
    }
}

impl DynDrop for DynValue<'_> {
    unsafe fn dyn_drop(&mut self) {
        // SAFETY: guaranteed by the caller.
        match self {
            Self::Compound(x) => unsafe { x.dyn_drop() },
            Self::Array(x) => unsafe { x.dyn_drop() },
            Self::String(x) => unsafe { x.dyn_drop() },
            _ => (),
        }
    }
}

impl DynClone for DynValue<'_> {
    unsafe fn dyn_clone(&mut self, out: &mut [u8]) -> Result<(), DynValueError> {
        // SAFETY: `out` is passed on as is, under the guarantees of the caller.
        match self {
            Self::Scalar(x) => unsafe { x.dyn_clone(out) },
            Self::Enum(x) => unsafe { x.dyn_clone(out) },
            Self::Compound(x) => unsafe { x.dyn_clone(out) },
            Self::Array(x) => unsafe { x.dyn_clone(out) },
            Self::String(x) => unsafe { x.dyn_clone(out) },
        }
    }
}

impl Debug for DynValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Scalar(x) => Debug::fmt(&x, f),
            Self::Enum(x) => Debug::fmt(&x, f),
            Self::Compound(x) => Debug::fmt(&x, f),
            Self::Array(x) => Debug::fmt(&x, f),
            Self::String(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

/// An owned value with dynamic type.
pub struct OwnedDynValue {
    tp: TypeDescriptor,
    buf: Box<[u8]>,
}

impl OwnedDynValue {
    /// Constructs a new `OwnedDynValue` from the given value.
    pub fn new<T: H5Type>(value: T) -> Self {
        let ptr = (&value as *const T).cast::<u8>();
        let len = mem::size_of_val(&value);
        let buf = unsafe { std::slice::from_raw_parts(ptr, len) };
        mem::forget(value);
        Self { tp: T::type_descriptor(), buf: buf.to_owned().into_boxed_slice() }
    }

    /// Returns a borrowed version of the contained value.
    ///
    /// # Panics
    ///
    /// Panics if the value is, or contains, a reference, which is not supported.
    pub fn get(&self) -> DynValue<'_> {
        self.try_get().expect("unsupported dynamic value")
    }

    fn try_get(&self) -> Result<DynValue<'_>, DynValueError> {
        // SAFETY: the buffer holds a value of type `self.tp` which is owned by `self`: it was
        // either moved in by `OwnedDynValue::new()` (relying on the `H5Type` implementation),
        // cloned from such a value, or guaranteed by the caller of `from_raw()`.
        unsafe { DynValue::new_trusted(&self.tp, &self.buf) }
    }

    /// Returns the value's type descriptor.
    pub fn type_descriptor(&self) -> &TypeDescriptor {
        &self.tp
    }

    #[doc(hidden)]
    pub unsafe fn get_buf(&self) -> &[u8] {
        &self.buf
    }

    /// Constructs an `OwnedDynValue` from a type descriptor and the bytes of a value.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of `buf` is not equal to the size of `tp`, if a field
    /// of a compound type (at any nesting level of `tp`) does not fit within that compound
    /// type, or if `tp` contains a reference. Nothing is freed in that case.
    ///
    /// # Safety
    ///
    /// The lengths are verified, but the pointers of variable-length types are not: at all
    /// nesting levels of `tp`, the pointer of every `VarLenArray`, `VarLenAscii` and
    /// `VarLenUnicode` in `buf` must either be null, or point to a live value of that type.
    /// The returned value takes ownership of this data, which must have been allocated by
    /// the HDF5 library (or with the same allocator), as it is freed when the value is
    /// dropped.
    #[doc(hidden)]
    pub unsafe fn from_raw(tp: TypeDescriptor, buf: Box<[u8]>) -> Result<Self, DynValueError> {
        check_len(checked_size(&tp, Pointers::Trusted)?, buf.len())?;
        Ok(Self { tp, buf })
    }

    /// Tries to downcast the value to a concrete type.
    ///
    /// # Errors
    ///
    /// If the type descriptors of `self` and `T` are not equal, this will fail and return a
    /// `Result::Err` containing the original value. The same happens if the size of the
    /// contained buffer is not equal to the size of `T`.
    pub fn cast<T: H5Type>(mut self) -> Result<T, Self> {
        use mem::MaybeUninit;
        // The length check guards the unsafe copy below.
        if self.tp != T::type_descriptor() || self.buf.len() != mem::size_of::<T>() {
            return Err(self);
        }
        let mut out = MaybeUninit::<T>::uninit();
        unsafe {
            ptr::copy_nonoverlapping(
                self.buf.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                self.buf.len(),
            );
        }
        // For safety we must ensure any nested structures are not live at the same time,
        // as this could cause a double free in `dyn_drop`.
        // We must deallocate only the top level of Self

        // The zero-sized array has a special case to not drop ptr if len is zero,
        // so `dyn_drop` of `DynArray` is a nop
        self.tp = <[u8; 0]>::type_descriptor();
        // We must also swap out the buffer to ensure we can create the `DynValue`
        let mut b: Box<[u8]> = Box::new([]);
        mem::swap(&mut self.buf, &mut b);

        Ok(unsafe { out.assume_init() })
    }
}

impl<T: H5Type> From<T> for OwnedDynValue {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl Drop for OwnedDynValue {
    fn drop(&mut self) {
        // Never panic in the destructor: a value which can not be interpreted (a reference)
        // does not own anything that could be freed here.
        if let Ok(mut value) = self.try_get() {
            // SAFETY: an `OwnedDynValue` owns the variable-length data its buffer refers to,
            // allocated with the allocator of this crate (see `new()`, `from_raw()` and
            // `clone()`). This is the destructor, so it runs once and the buffer is not
            // interpreted again; `cast()` swaps in an empty value before it gets here.
            unsafe { value.dyn_drop() };
        }
    }
}

impl Clone for OwnedDynValue {
    /// # Panics
    ///
    /// Panics if the value is, or contains, a reference, which is not supported, or if
    /// memory for a copy of its variable-length data can not be allocated.
    fn clone(&self) -> Self {
        let mut buf = self.buf.clone();
        // SAFETY: `buf` is a bitwise copy of the buffer of `self`. Should the clone fail,
        // the panic discards `buf` as plain bytes, so it never becomes an owning value.
        if let Err(err) = unsafe { self.get().dyn_clone(&mut buf) } {
            panic!("unable to clone a dynamic value: {err}");
        }
        Self { tp: self.tp.clone(), buf }
    }
}

impl PartialEq for OwnedDynValue {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

impl Debug for OwnedDynValue {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(&self.get(), f)
    }
}

impl Display for OwnedDynValue {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};
    use std::str::FromStr;

    use unindent::unindent;

    use crate::array::VarLenArray;
    use crate::h5type::{TypeDescriptor as TD, *};
    use crate::string::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};

    use super::*;

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    #[repr(i16)]
    enum Color {
        Red = -10_000,
        Green = 0,
        Blue = 10_000,
    }

    #[derive(Copy, Clone, Debug, PartialEq)]
    #[repr(C)]
    pub struct Point {
        coords: [f32; 2],
        color: Color,
        nice: bool,
    }

    #[derive(Clone, Debug, PartialEq)]
    #[repr(C)]
    struct Data {
        points: VarLenArray<Point>,
        fa: FixedAscii<5>,
        fu: FixedUnicode<5>,
        va: VarLenAscii,
        vu: VarLenUnicode,
    }

    #[derive(Clone, Debug, PartialEq)]
    #[repr(C)]
    struct BigStruct {
        ints: (i8, i16, i32, i64),
        uints: (u8, u16, u32, u64),
        floats: (f32, f64),
        data: Data,
    }

    fn td_color() -> TD {
        TD::Enum(EnumType {
            size: IntSize::U2,
            signed: true,
            members: vec![
                EnumMember { name: "Red".into(), value: -10_000i16 as _ },
                EnumMember { name: "Green".into(), value: 0 },
                EnumMember { name: "Blue".into(), value: 10_000 },
            ],
        })
    }

    fn td_point() -> TD {
        let coords = TD::FixedArray(Box::new(TD::Float(FloatSize::U4)), 2);
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("coords", coords, offset_of!(Point, coords), 0),
                    CompoundField::new("color", td_color(), offset_of!(Point, color), 1),
                    CompoundField::new("nice", TD::Boolean, offset_of!(Point, nice), 2),
                ]
                .as_ref(),
            ),
            size: size_of::<Point>(),
        })
    }

    fn td_data() -> TD {
        let points = TD::VarLenArray(Box::new(td_point()));
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("points", points, offset_of!(Data, points), 0),
                    CompoundField::new("fa", TD::FixedAscii(5), offset_of!(Data, fa), 1),
                    CompoundField::new("fu", TD::FixedUnicode(5), offset_of!(Data, fu), 2),
                    CompoundField::new("va", TD::VarLenAscii, offset_of!(Data, va), 3),
                    CompoundField::new("vu", TD::VarLenUnicode, offset_of!(Data, vu), 4),
                ]
                .as_ref(),
            ),
            size: size_of::<Data>(),
        })
    }

    fn td_big_struct() -> TD {
        let ints = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<i32>("2", offset_of!((i8, i16, i32, i64), 2), 2),
                    CompoundField::typed::<i16>("1", offset_of!((i8, i16, i32, i64), 1), 1),
                    CompoundField::typed::<i8>("0", offset_of!((i8, i16, i32, i64), 0), 0),
                    CompoundField::typed::<i64>("3", offset_of!((i8, i16, i32, i64), 3), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<(i8, i16, i32, i64)>(),
        });
        let uints = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<u32>("2", offset_of!((u8, u16, u32, u64), 2), 2),
                    CompoundField::typed::<u16>("1", offset_of!((u8, u16, u32, u64), 1), 1),
                    CompoundField::typed::<u8>("0", offset_of!((u8, u16, u32, u64), 0), 0),
                    CompoundField::typed::<u64>("3", offset_of!((u8, u16, u32, u64), 3), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<(u8, u16, u32, u64)>(),
        });
        let floats = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<f32>("0", offset_of!((f32, f64), 0), 0),
                    CompoundField::typed::<f64>("1", offset_of!((f32, f64), 1), 1),
                ]
                .as_ref(),
            ),
            size: size_of::<(f32, f64)>(),
        });
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("ints", ints, offset_of!(BigStruct, ints), 0),
                    CompoundField::new("uints", uints, offset_of!(BigStruct, uints), 1),
                    CompoundField::new("floats", floats, offset_of!(BigStruct, floats), 2),
                    CompoundField::new("data", td_data(), offset_of!(BigStruct, data), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<BigStruct>(),
        })
    }

    fn big_struct_1() -> BigStruct {
        BigStruct {
            ints: (-10, 20, -30, 40),
            uints: (30, 40, 50, 60),
            floats: (-3.14, 2.71),
            data: Data {
                points: VarLenArray::from_slice(
                    [
                        Point { coords: [-1.0, 2.0], color: Color::Red, nice: true },
                        Point { coords: [0.1, 0.], color: Color::Green, nice: false },
                        Point { coords: [10., 0.], color: Color::Blue, nice: true },
                    ]
                    .as_ref(),
                ),
                fa: FixedAscii::from_ascii(b"12345").unwrap(),
                fu: FixedUnicode::from_str("∀").unwrap(),
                va: VarLenAscii::from_ascii(b"wat").unwrap(),
                vu: VarLenUnicode::from_str("⨁∀").unwrap(),
            },
        }
    }

    fn big_struct_2() -> BigStruct {
        BigStruct {
            ints: (1, 2, 3, 4),
            uints: (3, 4, 5, 6),
            floats: (-1., 2.),
            data: Data {
                points: VarLenArray::from_slice([].as_ref()),
                fa: FixedAscii::from_ascii(b"").unwrap(),
                fu: FixedUnicode::from_str("").unwrap(),
                va: VarLenAscii::from_ascii(b"").unwrap(),
                vu: VarLenUnicode::from_str("").unwrap(),
            },
        }
    }

    unsafe impl crate::h5type::H5Type for BigStruct {
        fn type_descriptor() -> TypeDescriptor {
            td_big_struct()
        }
    }

    #[test]
    fn test_dyn_value_from() {
        assert_eq!(OwnedDynValue::from(-42i16), OwnedDynValue::new(-42i16));
        let s = big_struct_2();
        assert_eq!(OwnedDynValue::from(s.clone()), OwnedDynValue::new(s.clone()));
    }

    #[test]
    fn test_dyn_value_clone_drop() {
        let val1 = OwnedDynValue::new(big_struct_1());
        let val2 = OwnedDynValue::new(big_struct_2());

        assert_eq!(val1, val1);
        assert_eq!(val1.clone(), val1);
        assert_eq!(val1.clone(), val1.clone().clone());

        assert_eq!(val2, val2);
        assert_eq!(val2.clone(), val2);
        assert_eq!(val2.clone(), val2.clone().clone());

        assert_ne!(val1, val2);
        assert_ne!(val2, val1);
    }

    #[test]
    fn test_dyn_value_new() {
        // plain data can be viewed, at any alignment
        let tp = TD::Integer(IntSize::U4);
        let buf = [&[0u8][..], &7i32.to_ne_bytes()].concat();
        assert_eq!(format!("{}", DynValue::try_new(&tp, &buf[1..]).unwrap()), "7");
        let tp = TD::FixedArray(Box::new(TD::Integer(IntSize::U2)), 2);
        let buf = [1i16.to_ne_bytes(), 2i16.to_ne_bytes()].concat();
        assert_eq!(format!("{}", DynValue::try_new(&tp, &buf).unwrap()), "[1, 2]");
        let elem = TD::Integer(IntSize::U2);
        assert_eq!(format!("{}", DynArray::try_new(&elem, &buf, Some(2)).unwrap()), "[1, 2]");
        let compound = CompoundType {
            fields: vec![
                CompoundField::typed::<i8>("a", 0, 0),
                CompoundField::new("s", TD::FixedAscii(3), 1, 1),
            ],
            size: 4,
        };
        let expected = "{a: 5, s: \"abc\"}";
        assert_eq!(format!("{}", DynCompound::try_new(&compound, b"\x05abc").unwrap()), expected);
        let tp = TD::Compound(compound);
        assert_eq!(format!("{}", DynValue::try_new(&tp, b"\x05abc").unwrap()), expected);
        let tp = TD::FixedArray(Box::new(td_point()), 0);
        assert_eq!(format!("{}", DynValue::try_new(&tp, &[]).unwrap()), "[]");
    }

    #[test]
    fn test_dyn_value_new_size_mismatch() {
        let mismatch = |expected, actual| Some(DynValueError::SizeMismatch { expected, actual });

        assert_eq!(DynValue::try_new(&TD::Integer(IntSize::U8), &[0; 1]).err(), mismatch(8, 1));
        assert_eq!(DynValue::try_new(&TD::Unsigned(IntSize::U1), &[0; 2]).err(), mismatch(1, 2));
        assert_eq!(DynValue::try_new(&TD::Float(FloatSize::U8), &[0; 4]).err(), mismatch(8, 4));
        assert_eq!(DynValue::try_new(&TD::Boolean, &[]).err(), mismatch(1, 0));
        assert_eq!(DynValue::try_new(&td_color(), &[0; 1]).err(), mismatch(2, 1));
        assert_eq!(DynValue::try_new(&TD::FixedAscii(3), &[0; 2]).err(), mismatch(3, 2));
        assert_eq!(DynValue::try_new(&TD::FixedUnicode(3), &[0; 4]).err(), mismatch(3, 4));

        let elem = TD::Unsigned(IntSize::U1);
        let tp = TD::FixedArray(Box::new(elem.clone()), 64);
        assert_eq!(DynValue::try_new(&tp, &[0; 1]).err(), mismatch(64, 1));
        assert_eq!(DynArray::try_new(&elem, &[0; 1], Some(64)).err(), mismatch(64, 1));
        assert_eq!(DynArray::try_new(&elem, &[0; 65], Some(64)).err(), mismatch(64, 65));

        let tp = td_point();
        let TD::Compound(compound) = &tp else { unreachable!() };
        assert_eq!(DynValue::try_new(&tp, &[0; 1]).err(), mismatch(size_of::<Point>(), 1));
        assert_eq!(DynCompound::try_new(compound, &[0; 1]).err(), mismatch(size_of::<Point>(), 1));
    }

    #[test]
    fn test_dyn_value_new_invalid_layout() {
        let invalid = Some(DynValueError::InvalidLayout);

        // a field which does not fit within its compound type
        for (offset, size) in [(1, 4), (4, 4), (usize::MAX, 4), (0, 3)] {
            let compound =
                CompoundType { fields: vec![CompoundField::typed::<u32>("a", offset, 0)], size };
            let buf = vec![0u8; size];
            assert_eq!(DynCompound::try_new(&compound, &buf).err(), invalid);
            let tp = TD::Compound(compound);
            assert_eq!(DynValue::try_new(&tp, &buf).err(), invalid);
            // also when nested
            let nested = TD::FixedArray(Box::new(tp.clone()), 1);
            assert_eq!(DynValue::try_new(&nested, &buf).err(), invalid);
            assert_eq!(DynArray::try_new(&tp, &buf, Some(1)).err(), invalid);
            let nested = TD::Compound(CompoundType {
                fields: vec![CompoundField::new("inner", tp.clone(), 0, 0)],
                size,
            });
            assert_eq!(DynValue::try_new(&nested, &buf).err(), invalid);
            let res = unsafe { OwnedDynValue::from_raw(nested, buf.into_boxed_slice()) };
            assert_eq!(res.err(), invalid);
        }

        // a size which does not fit in a `usize`
        let elem = TD::Unsigned(IntSize::U8);
        let tp = TD::FixedArray(Box::new(elem.clone()), usize::MAX);
        assert_eq!(DynValue::try_new(&tp, &[0; 8]).err(), invalid);
        assert_eq!(DynArray::try_new(&elem, &[0; 8], Some(usize::MAX)).err(), invalid);
        let tp = TD::FixedArray(Box::new(TD::FixedArray(Box::new(elem), usize::MAX / 8)), 2);
        assert_eq!(DynValue::try_new(&tp, &[0; 8]).err(), invalid);
    }

    #[test]
    fn test_dyn_value_new_varlen() {
        // types which hold a pointer are rejected, even if the buffer has the right size and
        // the pointers are null
        let varlen = [
            TD::VarLenAscii,
            TD::VarLenUnicode,
            TD::VarLenArray(Box::new(TD::Unsigned(IntSize::U1))),
        ];
        for inner in varlen {
            let compound = CompoundType {
                fields: vec![
                    CompoundField::typed::<u64>("a", 0, 0),
                    CompoundField::new("b", inner.clone(), 8, 1),
                ],
                size: 8 + inner.size(),
            };
            let buf = vec![0u8; compound.size];
            assert_eq!(
                DynCompound::try_new(&compound, &buf).err(),
                Some(DynValueError::VarLenType)
            );
            let buf = vec![0u8; inner.size()];
            assert_eq!(
                DynArray::try_new(&inner, &buf, Some(1)).err(),
                Some(DynValueError::VarLenType)
            );

            let nested = [
                inner.clone(),
                TD::FixedArray(Box::new(inner.clone()), 2),
                TD::FixedArray(Box::new(TD::FixedArray(Box::new(inner.clone()), 1)), 1),
                TD::Compound(compound),
            ];
            for tp in nested {
                let buf = vec![0u8; tp.size()];
                assert_eq!(DynValue::try_new(&tp, &buf).err(), Some(DynValueError::VarLenType));
                // the bytes of a live value are accepted by an `OwnedDynValue`
                let val = unsafe { OwnedDynValue::from_raw(tp, buf.into_boxed_slice()) }.unwrap();
                assert_eq!(val.clone(), val);
                let _ = format!("{val:?}");
            }
        }

        // a variable-length array can not be constructed from bytes at all
        let elem = TD::Unsigned(IntSize::U1);
        let buf = [0u8; size_of::<hvl_t>()];
        assert_eq!(DynArray::try_new(&elem, &buf, None).err(), Some(DynValueError::VarLenType));
    }

    #[test]
    fn test_dyn_value_new_unchecked_pointers() {
        // a borrowed view of the bytes of live values with variable-length data
        let tp = td_big_struct();
        for data in [big_struct_1(), big_struct_2()] {
            let ptr = (&raw const data).cast::<u8>();
            let buf = unsafe { slice::from_raw_parts(ptr, size_of::<BigStruct>()) };
            let val = unsafe { DynValue::new_unchecked_pointers(&tp, buf) }.unwrap();
            let owned = OwnedDynValue::new(data.clone());
            assert_eq!(val, owned.get());
            assert_eq!(format!("{val:?}"), format!("{owned:?}"));
            // nothing was freed by the view
            drop(val);
            assert_eq!(data, data.clone());
        }

        // null pointers are accepted
        let tp = td_data();
        let buf = vec![0u8; tp.size()];
        let val = unsafe { DynValue::new_unchecked_pointers(&tp, &buf) }.unwrap();
        assert_eq!(format!("{val:?}"), r#"{points: [], fa: "", fu: "", va: "", vu: ""}"#);

        // the lengths and the layout are still verified
        let res = unsafe { DynValue::new_unchecked_pointers(&tp, &buf[1..]) };
        let (expected, actual) = (tp.size(), tp.size() - 1);
        assert_eq!(res.err(), Some(DynValueError::SizeMismatch { expected, actual }));
        for tp in [TD::VarLenAscii, TD::VarLenArray(Box::new(TD::Unsigned(IntSize::U1)))] {
            let res = unsafe { DynValue::new_unchecked_pointers(&tp, &[0; 1]) };
            let expected = tp.size();
            assert_eq!(res.err(), Some(DynValueError::SizeMismatch { expected, actual: 1 }));
        }
        let elem = TD::Compound(CompoundType {
            fields: vec![CompoundField::new("s", TD::VarLenAscii, 1, 0)],
            size: size_of::<usize>(),
        });
        let tp = TD::VarLenArray(Box::new(elem));
        let res = unsafe { DynValue::new_unchecked_pointers(&tp, &[0; size_of::<hvl_t>()]) };
        assert_eq!(res.err(), Some(DynValueError::InvalidLayout));
    }

    #[test]
    fn test_dyn_value_new_reference() {
        let unsupported = Some(DynValueError::UnsupportedReference);
        let tp = TD::Reference(crate::Reference::Object);
        let buf = vec![0u8; tp.size()];
        assert_eq!(DynValue::try_new(&tp, &buf).err(), unsupported);
        let nested = TD::FixedArray(Box::new(tp.clone()), 1);
        assert_eq!(DynValue::try_new(&nested, &buf).err(), unsupported);
        let res = unsafe { OwnedDynValue::from_raw(tp, buf.into_boxed_slice()) };
        assert_eq!(res.err(), unsupported);
    }

    #[test]
    fn test_dyn_value_error_display() {
        let err = DynValue::try_new(&TD::Integer(IntSize::U8), &[0; 1]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "dyn value error: buffer of 1 bytes does not match type of 8 bytes"
        );
        assert!(DynValueError::AllocationFailed.to_string().contains("allocate"));
        let err: Box<dyn std::error::Error> = Box::new(DynValueError::VarLenType);
        assert!(err.to_string().contains("variable-length"));
    }

    #[test]
    fn test_owned_dyn_value_from_raw() {
        let mismatch = |expected, actual| Some(DynValueError::SizeMismatch { expected, actual });

        // the length of the buffer is verified
        let tp = TD::Unsigned(IntSize::U8);
        let res = unsafe { OwnedDynValue::from_raw(tp.clone(), Box::new([1u8; 64])) };
        assert_eq!(res.err(), mismatch(8, 64));
        for tp in [tp, TD::VarLenUnicode, TD::VarLenArray(Box::new(TD::Unsigned(IntSize::U1)))] {
            let size = tp.size();
            let res = unsafe { OwnedDynValue::from_raw(tp, Box::new([0u8; 1])) };
            assert_eq!(res.err(), mismatch(size, 1));
        }

        let buf = Box::new(42u64.to_ne_bytes());
        let val = unsafe { OwnedDynValue::from_raw(TD::Unsigned(IntSize::U8), buf) }.unwrap();
        assert_eq!(val, OwnedDynValue::new(42u64));
        assert_eq!(val.clone().cast::<u64>().unwrap(), 42);
        assert!(val.cast::<u32>().is_err());
    }

    #[test]
    fn test_malloc_copy() {
        // an empty allocation is refused, as its null pointer could be taken for a failure
        assert_eq!(malloc_copy(&[], 0).err(), Some(DynValueError::InvalidLayout));

        let ptr = malloc_copy(b"abc", 4).unwrap();
        assert_eq!(unsafe { slice::from_raw_parts(ptr, 3) }, b"abc");
        unsafe { crate::free(ptr.cast()) };

        // never copies more than was allocated
        assert_eq!(malloc_copy(b"abc", 2).err(), Some(DynValueError::InvalidLayout));
    }

    #[test]
    fn test_dyn_value_clone_empty_varlen() {
        // an empty variable-length array and string with non-null pointers
        #[derive(Clone, Debug, PartialEq)]
        #[repr(C)]
        struct Empty {
            array: VarLenArray<u32>,
            string: VarLenUnicode,
        }
        unsafe impl crate::h5type::H5Type for Empty {
            fn type_descriptor() -> TypeDescriptor {
                type Array = VarLenArray<u32>;
                TD::Compound(CompoundType {
                    fields: vec![
                        CompoundField::typed::<Array>("array", offset_of!(Empty, array), 0),
                        CompoundField::typed::<VarLenUnicode>(
                            "string",
                            offset_of!(Empty, string),
                            1,
                        ),
                    ],
                    size: size_of::<Empty>(),
                })
            }
        }
        let tp = Empty::type_descriptor();
        let mut buf = vec![0u8; size_of::<Empty>()];
        let array = malloc_copy(&[], 1).unwrap();
        let string = malloc_copy(&[0], 1).unwrap();
        let hvl = hvl_t { len: 0, ptr: array.cast() };
        write_raw(&mut buf[offset_of!(Empty, array)..][..size_of::<hvl_t>()], hvl).unwrap();
        write_raw(&mut buf[offset_of!(Empty, string)..][..size_of::<usize>()], string).unwrap();

        let val = unsafe { OwnedDynValue::from_raw(tp, buf.into_boxed_slice()) }.unwrap();
        let cloned = val.clone();
        assert_eq!(cloned, val);
        assert_eq!(format!("{cloned:?}"), r#"{array: [], string: ""}"#);
        // the empty array is not allocated, and the string has its own allocation
        let cloned_buf = unsafe { cloned.get_buf() };
        let hvl: hvl_t =
            read_raw(&cloned_buf[offset_of!(Empty, array)..][..size_of::<hvl_t>()]).unwrap();
        assert_eq!((hvl.len, hvl.ptr.is_null()), (0, true));
        let cloned_string: *mut u8 =
            read_raw(&cloned_buf[offset_of!(Empty, string)..][..size_of::<usize>()]).unwrap();
        assert!(!cloned_string.is_null());
        assert_ne!(cloned_string, string);
        // and it converts to the typed value
        let empty = cloned.cast::<Empty>().ok().unwrap();
        assert_eq!((empty.array.len(), empty.string.as_str()), (0, ""));
    }

    #[test]
    fn test_dyn_value_null_varlen() {
        // a null pointer with a non-zero length must not be dereferenced
        let tp = TD::VarLenArray(Box::new(TD::Integer(IntSize::U4)));
        for len in [3, usize::MAX] {
            let mut buf = [0u8; size_of::<hvl_t>()];
            buf[offset_of!(hvl_t, len)..][..size_of::<usize>()].copy_from_slice(&len.to_ne_bytes());
            let val = unsafe { OwnedDynValue::from_raw(tp.clone(), Box::new(buf)) }.unwrap();
            assert_eq!(format!("{val:?}"), "[]");
            assert_eq!(val.clone(), val);
        }
    }

    #[test]
    fn test_dyn_value_display() {
        let val1 = OwnedDynValue::new(big_struct_1());
        let val2 = OwnedDynValue::new(big_struct_2());

        let val1_flat = unindent(
            "\
             {ints: {2: -30, 1: 20, 0: -10, 3: 40}, \
             uints: {2: 50, 1: 40, 0: 30, 3: 60}, \
             floats: {0: -3.14, 1: 2.71}, \
             data: {points: [{coords: [-1.0, 2.0], color: Red, nice: true}, \
             {coords: [0.1, 0.0], color: Green, nice: false}, \
             {coords: [10.0, 0.0], color: Blue, nice: true}], \
             fa: \"12345\", fu: \"∀\", va: \"wat\", vu: \"⨁∀\"}}",
        );

        let val1_nice = unindent(
            r#"
        {
            ints: {
                2: -30,
                1: 20,
                0: -10,
                3: 40,
            },
            uints: {
                2: 50,
                1: 40,
                0: 30,
                3: 60,
            },
            floats: {
                0: -3.14,
                1: 2.71,
            },
            data: {
                points: [
                    {
                        coords: [
                            -1.0,
                            2.0,
                        ],
                        color: Red,
                        nice: true,
                    },
                    {
                        coords: [
                            0.1,
                            0.0,
                        ],
                        color: Green,
                        nice: false,
                    },
                    {
                        coords: [
                            10.0,
                            0.0,
                        ],
                        color: Blue,
                        nice: true,
                    },
                ],
                fa: "12345",
                fu: "∀",
                va: "wat",
                vu: "⨁∀",
            },
        }"#,
        );

        let val2_flat = unindent(
            "\
             {ints: {2: 3, 1: 2, 0: 1, 3: 4}, \
             uints: {2: 5, 1: 4, 0: 3, 3: 6}, \
             floats: {0: -1.0, 1: 2.0}, \
             data: {points: [], fa: \"\", fu: \"\", va: \"\", vu: \"\"}}",
        );

        let val2_nice = unindent(
            r#"
            {
                ints: {
                    2: 3,
                    1: 2,
                    0: 1,
                    3: 4,
                },
                uints: {
                    2: 5,
                    1: 4,
                    0: 3,
                    3: 6,
                },
                floats: {
                    0: -1.0,
                    1: 2.0,
                },
                data: {
                    points: [],
                    fa: "",
                    fu: "",
                    va: "",
                    vu: "",
                },
            }"#,
        );

        assert_eq!(format!("{}", val1), val1_flat);
        assert_eq!(format!("{:?}", val1), val1_flat);
        assert_eq!(format!("{:#?}", val1.clone()), val1_nice);

        assert_eq!(format!("{}", val2), val2_flat);
        assert_eq!(format!("{:?}", val2), val2_flat);
        assert_eq!(format!("{:#?}", val2.clone()), val2_nice);
    }
}
