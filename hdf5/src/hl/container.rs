use std::convert::TryInto;
use std::fmt::{self, Debug};
use std::io;
use std::mem;
use std::ops::Deref;

use ndarray::{Array, Array1, Array2, ArrayD, ArrayView, ArrayView1};

use hdf5_sys::h5a::{H5Aget_space, H5Aget_storage_size, H5Aget_type, H5Aread, H5Awrite};
use hdf5_sys::h5d::{H5Dget_space, H5Dget_storage_size, H5Dget_type, H5Dread, H5Dwrite};
use hdf5_sys::h5p::{H5Pcopy, H5Pcreate};

use crate::hl::plist::dataset_transfer::DatasetTransfer;
use crate::hl::selection::RawSelection;
use crate::internal_prelude::*;

/// Returns the number of elements in an array of the given shape.
///
/// The shape of a dataset comes from the file, where each dimension is an independent 64-bit
/// number that HDF5 does not check the product of, so the product can overflow.
fn checked_size(shape: &[Ix]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1_usize, |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| format!("Number of elements in shape {shape:?} overflows usize").into())
}

/// A type for reading data from a [`Container`].
#[derive(Debug)]
pub struct Reader<'a> {
    obj: &'a Container,
    conv: Conversion,
    xfer: Option<DatasetTransfer>,
}

impl<'a> Reader<'a> {
    /// Creates a reader for a dataset/attribute.
    ///
    /// Any conversions (including hard/soft) are allowed by default.
    pub fn new(obj: &'a Container) -> Self {
        Self { obj, conv: Conversion::Soft, xfer: None }
    }

    /// Read datasets with the given transfer properties, e.g. a collective MPI-IO transfer.
    /// Attributes are read without them, as HDF5 takes none for an attribute.
    ///
    /// With a transfer property list set, a read of an empty selection still calls into HDF5
    /// (selecting nothing), since a collective transfer needs every rank to take part. Errors
    /// before that call (e.g. an invalid selection) are not shared between ranks: a rank failing
    /// there leaves the others waiting in the collective call.
    pub fn transfer(mut self, plist: &DatasetTransfer) -> Self {
        self.xfer = Some(plist.clone());
        self
    }

    /// Set maximum allowed conversion level.
    pub fn conversion(mut self, conv: Conversion) -> Self {
        self.conv = conv;
        self
    }

    /// Disallow all conversions.
    pub fn no_convert(mut self) -> Self {
        self.conv = Conversion::NoOp;
        self
    }

    fn read_into_buf<T: H5Type>(
        &self, buf: *mut T, fspace: Option<&Dataspace>, mspace: Option<&Dataspace>,
    ) -> Result<()> {
        let file_dtype = self.obj.dtype()?;
        let mem_dtype = Datatype::from_type::<T>()?;
        file_dtype.ensure_convertible(&mem_dtype, self.conv)?;
        let (obj_id, tp_id) = (self.obj.id(), mem_dtype.id());

        if self.obj.is_attr() {
            h5try!(H5Aread(obj_id, tp_id, buf.cast()));
        } else {
            let fspace_id = fspace.map_or(H5S_ALL, |f| f.id());
            let mspace_id = mspace.map_or(H5S_ALL, |m| m.id());
            // copied, as the vlen memory manager is set on it below; unlike a write, a read
            // therefore does not record how the transfer was done on the caller's list
            let xfer = match &self.xfer {
                Some(plist) => PropertyList::from_id(h5try!(H5Pcopy(plist.id())))?,
                None => {
                    PropertyList::from_id(h5call!(H5Pcreate(*crate::globals::H5P_DATASET_XFER))?)?
                }
            };
            if !hdf5_types::USING_H5_ALLOCATOR {
                crate::hl::plist::set_vlen_manager_libc(xfer.id())?;
            }
            h5try!(H5Dread(obj_id, tp_id, mspace_id, fspace_id, xfer.id(), buf.cast()));
        }
        Ok(())
    }

    /// Reads a slice of an n-dimensional array.
    /// If the dimensionality `D` has a fixed number of dimensions, it must match the dimensionality of
    /// the slice, after singleton dimensions are dropped.
    /// Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn read_slice<T, S, D>(&self, selection: S) -> Result<Array<T, D>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;

        let out_shape = selection.out_shape(obj_space.shape())?;
        let out_size: Ix = checked_size(&out_shape)?;
        let fspace = obj_space.select(selection)?;

        if let Some(ndim) = D::NDIM {
            let out_ndim = out_shape.len();
            ensure!(ndim == out_ndim, "Selection ndim ({}) != array ndim ({})", out_ndim, ndim);
        } else {
            let fsize = fspace.selection_size();
            ensure!(
                out_size == fsize,
                "Selected size mismatch: {} != {} (shouldn't happen)",
                out_size,
                fsize
            );
        }

        if out_size == 0 {
            // a collective transfer needs every rank to take part, one reading nothing included
            if self.xfer.is_some() {
                let fspace = obj_space.select_raw(RawSelection::None)?;
                let mspace = Dataspace::try_new(&out_shape)?.select_raw(RawSelection::None)?;
                let mut buf: Vec<T> = Vec::new();
                self.read_into_buf(buf.as_mut_ptr(), Some(&fspace), Some(&mspace))?;
            }
            Ok(ArrayD::from_shape_vec(out_shape, vec![])?.into_dimensionality()?)
        } else if obj_space.ndim() == 0 {
            self.read()
        } else {
            let mspace = Dataspace::try_new(&out_shape)?;
            let mut buf = Vec::with_capacity(out_size);
            self.read_into_buf(buf.as_mut_ptr(), Some(&fspace), Some(&mspace))?;
            unsafe {
                buf.set_len(out_size);
            };
            let arr = ArrayD::from_shape_vec(out_shape, buf)?;
            Ok(arr.into_dimensionality()?)
        }
    }

    /// Reads a dataset/attribute into an n-dimensional array.
    ///
    /// If the array has a fixed number of dimensions, it must match the dimensionality
    /// of the dataset/attribute.
    pub fn read<T: H5Type, D: ndarray::Dimension>(&self) -> Result<Array<T, D>> {
        let shape = self.obj.get_shape()?;
        if let Some(ndim) = D::NDIM {
            let obj_ndim = shape.ndim();
            ensure!(obj_ndim == ndim, "ndim mismatch: expected {}, got {}", ndim, obj_ndim);
        }
        let vec = self.read_raw()?;
        let arr = ArrayD::from_shape_vec(shape, vec)?;
        Ok(arr.into_dimensionality()?)
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_raw<T: H5Type>(&self) -> Result<Vec<T>> {
        let space = self.obj.space()?;
        // HDF5 counts the elements without an overflow check, and reads by that count
        checked_size(&space.shape())?;
        let size = space.size();
        let mut vec = Vec::with_capacity(size);
        self.read_into_buf(vec.as_mut_ptr(), None, None).map(|()| {
            unsafe {
                vec.set_len(size);
            };
            vec
        })
    }

    /// Reads a dataset/attribute into an existing buffer in memory order.
    pub fn read_into_raw<T>(&self, buff: &mut [T]) -> Result<usize>
    where
        T: H5Type + Copy,
    {
        let space = self.obj.space()?;
        // HDF5 counts the elements without an overflow check, and reads by that count
        checked_size(&space.shape())?;
        let obj_size = space.size();

        if buff.len() < obj_size {
            fail!("Buffer size does not match with dataset");
        }

        self.read_into_buf(buff.as_mut_ptr(), None, None)?;
        Ok(obj_size)
    }

    /// Reads a dataset/attribute into a 1-dimensional array.
    ///
    /// The dataset/attribute must be 1-dimensional.
    pub fn read_1d<T: H5Type>(&self) -> Result<Array1<T>> {
        self.read()
    }

    /// Reads the given `slice` of the dataset into a 1-dimensional array.
    /// The slice must yield a 1-dimensional result.
    pub fn read_slice_1d<T, S>(&self, selection: S) -> Result<Array1<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.read_slice(selection)
    }

    /// Reads a dataset/attribute into a 2-dimensional array.
    ///
    /// The dataset/attribute must be 2-dimensional.
    pub fn read_2d<T: H5Type>(&self) -> Result<Array2<T>> {
        self.read()
    }

    /// Reads the given `slice` of the dataset into a 2-dimensional array.
    /// The slice must yield a 2-dimensional result.
    pub fn read_slice_2d<T, S>(&self, selection: S) -> Result<Array2<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.read_slice(selection)
    }

    /// Reads a dataset/attribute into an array with dynamic number of dimensions.
    pub fn read_dyn<T: H5Type>(&self) -> Result<ArrayD<T>> {
        self.read()
    }

    /// Reads a scalar dataset/attribute.
    pub fn read_scalar<T: H5Type>(&self) -> Result<T> {
        let obj_ndim = self.obj.get_shape()?.ndim();
        ensure!(obj_ndim == 0, "ndim mismatch: expected scalar, got {}", obj_ndim);
        ensure!(self.obj.is_scalar(), "trying to read a non-scalar using a scalar method");
        let mut val = mem::MaybeUninit::<T>::uninit();
        self.read_into_buf(val.as_mut_ptr(), None, None).map(|()| unsafe { val.assume_init() })
    }
}

/// A type for writing data into a [`Container`].
#[derive(Debug)]
pub struct Writer<'a> {
    obj: &'a Container,
    conv: Conversion,
    xfer: Option<DatasetTransfer>,
}

impl<'a> Writer<'a> {
    /// Creates a writer for a dataset/attribute.
    ///
    /// Any conversions (including hard/soft) are allowed by default.
    pub fn new(obj: &'a Container) -> Self {
        Self { obj, conv: Conversion::Soft, xfer: None }
    }

    /// Write datasets with the given transfer properties, e.g. a collective MPI-IO transfer, which
    /// parallel HDF5 requires for writing a filtered (e.g. compressed) dataset from more than one
    /// rank. Attributes are written without them, as HDF5 takes none for an attribute. HDF5
    /// records how each write was done on the given list.
    ///
    /// With a transfer property list set, a write of an empty selection still calls into HDF5
    /// (selecting nothing), since a collective transfer needs every rank to take part. Errors
    /// before that call (e.g. an invalid selection) are not shared between ranks: a rank failing
    /// there leaves the others waiting in the collective call.
    pub fn transfer(mut self, plist: &DatasetTransfer) -> Self {
        self.xfer = Some(plist.clone());
        self
    }

    /// Set maximum allowed conversion level.
    pub fn conversion(mut self, conv: Conversion) -> Self {
        self.conv = conv;
        self
    }

    /// Disallow all conversions.
    pub fn no_convert(mut self) -> Self {
        self.conv = Conversion::NoOp;
        self
    }

    fn write_from_buf<T: H5Type>(
        &self, buf: *const T, fspace: Option<&Dataspace>, mspace: Option<&Dataspace>,
    ) -> Result<()> {
        let file_dtype = self.obj.dtype()?;
        let mem_dtype = Datatype::from_type::<T>()?;
        mem_dtype.ensure_convertible(&file_dtype, self.conv)?;
        let (obj_id, tp_id) = (self.obj.id(), mem_dtype.id());

        if self.obj.is_attr() {
            h5try!(H5Awrite(obj_id, tp_id, buf.cast()));
        } else {
            let fspace_id = fspace.map_or(H5S_ALL, |f| f.id());
            let mspace_id = mspace.map_or(H5S_ALL, |m| m.id());
            let xfer_id = self.xfer.as_ref().map_or(H5P_DEFAULT, |plist| plist.id());
            h5try!(H5Dwrite(obj_id, tp_id, mspace_id, fspace_id, xfer_id, buf.cast()));
        }
        Ok(())
    }

    /// Writes all data from the array `arr` into the given `slice` of the target dataset.
    /// The shape of `arr` must match the shape the set of elements included in the slice.
    /// If the array has a fixed number of dimensions, it must match the dimensionality of
    /// dataset. Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn write_slice<'b, A, T, S, D>(&self, arr: A, selection: S) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;

        let out_shape = selection.out_shape(obj_space.shape())?;
        let out_size: Ix = checked_size(&out_shape)?;
        let fspace = obj_space.select(selection)?;
        let view = arr.into();

        if let Some(ndim) = D::NDIM {
            let out_ndim = out_shape.len();
            ensure!(ndim == out_ndim, "Selection ndim ({}) != array ndim ({})", out_ndim, ndim);
        } else {
            let fsize = fspace.selection_size();
            ensure!(
                out_size == fsize,
                "Selected size mismatch: {} != {} (shouldn't happen)",
                out_size,
                fsize
            );
            ensure!(
                view.shape() == out_shape.as_slice(),
                "Shape mismatch: memory ({:?}) != destination ({:?})",
                view.shape(),
                out_shape
            );
        }

        if out_size == 0 {
            // a collective transfer needs every rank to take part, one writing nothing included
            if self.xfer.is_some() {
                let fspace = obj_space.select_raw(RawSelection::None)?;
                let mspace = Dataspace::try_new(view.shape())?.select_raw(RawSelection::None)?;
                self.write_from_buf(view.as_ptr(), Some(&fspace), Some(&mspace))?;
            }
            Ok(())
        } else if obj_space.ndim() == 0 {
            self.write(view)
        } else {
            let mspace = Dataspace::try_new(view.shape())?;
            // TODO: support strided arrays (C-ordering we have to require regardless)
            ensure!(
                view.is_standard_layout(),
                "Input array is not in standard layout or non-contiguous"
            );

            self.write_from_buf(view.as_ptr(), Some(&fspace), Some(&mspace))
        }
    }

    /// Writes an n-dimensional array view into a dataset/attribute.
    ///
    /// The shape of the view must match the shape of the dataset/attribute exactly.
    /// The input argument must be convertible to an array view (this includes slices).
    pub fn write<'b, A, T, D>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        D: ndarray::Dimension,
    {
        let view = arr.into();
        ensure!(
            view.is_standard_layout(),
            "input array is not in standard layout or is not contiguous"
        );

        let src = view.shape();
        let dst = &*self.obj.get_shape()?;
        if src != dst {
            fail!("shape mismatch when writing: memory = {:?}, destination = {:?}", src, dst);
        }

        self.write_from_buf(view.as_ptr(), None, None)
    }

    /// Writes a 1-dimensional array view into a dataset/attribute in memory order.
    ///
    /// The number of elements in the view must match the number of elements in the
    /// destination dataset/attribute. The input argument must be convertible to a
    /// 1-dimensional array view (this includes slices).
    pub fn write_raw<'b, A, T>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView1<'b, T>>,
        T: H5Type,
    {
        let view = arr.into();
        ensure!(
            view.is_standard_layout(),
            "input array is not in standard layout or is not contiguous"
        );

        let src = view.len();
        let dst = checked_size(&self.obj.get_shape()?)?;
        if src != dst {
            fail!("length mismatch when writing: memory = {:?}, destination = {:?}", src, dst);
        }
        self.write_from_buf(view.as_ptr(), None, None)
    }

    /// Writes a scalar dataset/attribute.
    pub fn write_scalar<T: H5Type>(&self, val: &T) -> Result<()> {
        let ndim = self.obj.get_shape()?.ndim();
        ensure!(ndim == 0, "ndim mismatch: expected scalar, got {}", ndim);
        self.write_from_buf(val as *const _, None, None)
    }
}

/// A reader for a 1-dimensional dataset of bytes.
#[derive(Debug, Clone)]
pub struct ByteReader {
    obj: Container,
    pos: u64,
    dt: Datatype,
    obj_space: Dataspace,
    xfer: PropertyList,
}

impl ByteReader {
    /// Creates a new `ByteReader` for the given [`Container`].
    ///
    /// # Panics
    /// Panics if `obj` is not 1-dimensional.
    ///
    /// # Errors
    ///
    /// Returns an error if `obj` does not contain bytes or if the underlying library calls fail.
    pub fn new(obj: &Container) -> Result<Self> {
        ensure!(!obj.is_attr(), "ByteReader cannot be used on attribute datasets");

        let obj = obj.clone();
        let file_dtype = obj.dtype()?;
        let mem_dtype = Datatype::from_type::<u8>()?;
        file_dtype.ensure_convertible(&mem_dtype, Conversion::NoOp)?;

        let obj_space = obj.space()?;
        ensure!(obj_space.shape().len() == 1, "Only rank 1 datasets can be read via ByteReader");
        let xfer = PropertyList::from_id(h5call!(H5Pcreate(*crate::globals::H5P_DATASET_XFER))?)?;
        if !hdf5_types::USING_H5_ALLOCATOR {
            crate::hl::plist::set_vlen_manager_libc(xfer.id())?;
        }
        Ok(Self { obj, pos: 0, obj_space, dt: mem_dtype, xfer })
    }

    fn dataset_len(&self) -> usize {
        self.obj_space.shape()[0]
    }

    fn remaining_len(&self) -> usize {
        self.dataset_len().saturating_sub(self.pos as usize)
    }

    /// Returns `true` if the reader has no more bytes to read.
    pub fn is_empty(&self) -> bool {
        self.pos >= self.dataset_len() as u64
    }
}

impl io::Read for ByteReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let pos = self.pos as usize;
        let amt = std::cmp::min(buf.len(), self.remaining_len());
        let selection = Selection::new(pos..pos + amt);
        let out_shape = selection.out_shape(self.obj_space.shape())?;
        let fspace = self.obj_space.select(selection)?;
        let mspace = Dataspace::try_new(&out_shape)?;
        h5call!(H5Dread(
            self.obj.id(),
            self.dt.id(),
            mspace.id(),
            fspace.id(),
            self.xfer.id(),
            buf.as_mut_ptr().cast()
        ))?;
        self.pos += amt as u64;
        Ok(out_shape[0])
    }
}

impl io::Seek for ByteReader {
    fn seek(&mut self, style: io::SeekFrom) -> io::Result<u64> {
        let (base_pos, offset) = match style {
            io::SeekFrom::Start(n) => {
                self.pos = n;
                return Ok(n);
            }
            io::SeekFrom::End(n) => (self.dataset_len() as u64, n),
            io::SeekFrom::Current(n) => (self.pos, n),
        };
        let new_pos = if offset.is_negative() {
            base_pos.checked_sub(offset.wrapping_abs() as u64)
        } else {
            base_pos.checked_add(offset as u64)
        };
        match new_pos {
            Some(n) => {
                self.pos = n;
                Ok(self.pos)
            }
            None => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing position",
            )),
        }
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.pos)
    }
}

#[repr(transparent)]
#[derive(Clone)]
/// An object which can be read or written to.
pub struct Container(Handle);

impl ObjectClass for Container {
    const NAME: &'static str = "container";
    const VALID_TYPES: &'static [H5I_type_t] = &[H5I_DATASET, H5I_ATTR];

    fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    fn handle(&self) -> &Handle {
        &self.0
    }
}

impl Debug for Container {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.debug_fmt(f)
    }
}

impl Deref for Container {
    type Target = Location;

    fn deref(&self) -> &Location {
        unsafe { self.transmute() }
    }
}

impl Container {
    pub(crate) fn is_attr(&self) -> bool {
        self.handle().id_type() == H5I_ATTR
    }

    /// Creates a reader wrapper for this dataset/attribute, allowing to
    /// set custom type conversion options when reading.
    pub fn as_reader(&self) -> Reader<'_> {
        Reader::new(self)
    }

    /// Creates a writer wrapper for this dataset/attribute, allowing to
    /// set custom type conversion options when writing.
    pub fn as_writer(&self) -> Writer<'_> {
        Writer::new(self)
    }

    /// Creates `ByteReader` which implements [`Read`](std::io::Read)
    /// and [`Seek`](std::io::Seek).
    ///
    /// ``ByteReader`` only supports 1-D `u8` datasets.
    pub fn as_byte_reader(&self) -> Result<ByteReader> {
        ByteReader::new(self)
    }

    /// Returns the datatype of the dataset/attribute.
    pub fn dtype(&self) -> Result<Datatype> {
        if self.is_attr() {
            Datatype::from_id(h5try!(H5Aget_type(self.id())))
        } else {
            Datatype::from_id(h5try!(H5Dget_type(self.id())))
        }
    }

    /// Returns the dataspace of the dataset/attribute.
    pub fn space(&self) -> Result<Dataspace> {
        if self.is_attr() {
            Dataspace::from_id(h5try!(H5Aget_space(self.id())))
        } else {
            Dataspace::from_id(h5try!(H5Dget_space(self.id())))
        }
    }

    #[doc(hidden)]
    pub fn get_shape(&self) -> Result<Vec<Ix>> {
        self.space().map(|s| s.shape())
    }

    /// Returns the shape of the dataset/attribute.
    pub fn shape(&self) -> Vec<Ix> {
        self.space().ok().map_or_else(Vec::new, |s| s.shape())
    }

    /// Returns the number of dimensions in the dataset/attribute.
    pub fn ndim(&self) -> usize {
        self.space().ok().map_or(0, |s| s.ndim())
    }

    /// Returns the total number of elements in the dataset/attribute.
    ///
    /// Fails if the number of elements does not fit a `usize`, which the shape stored in a
    /// file can be made to do.
    pub fn size(&self) -> Result<usize> {
        checked_size(&self.shape())
    }

    /// Returns whether this dataset/attribute is a scalar.
    pub fn is_scalar(&self) -> bool {
        self.space().ok().map_or(false, |s| s.is_scalar())
    }

    /// Returns the amount of file space required for the dataset/attribute. Note that this
    /// only accounts for the space which has actually been allocated (it can be equal to zero).
    pub fn storage_size(&self) -> u64 {
        if self.is_attr() {
            h5lock!(H5Aget_storage_size(self.id())) as _
        } else {
            h5lock!(H5Dget_storage_size(self.id())) as _
        }
    }

    /// Reads a dataset/attribute into an n-dimensional array.
    ///
    /// If the array has a fixed number of dimensions, it must match the dimensionality
    /// of the dataset/attribute.
    pub fn read<T: H5Type, D: ndarray::Dimension>(&self) -> Result<Array<T, D>> {
        self.as_reader().read()
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_raw<T: H5Type>(&self) -> Result<Vec<T>> {
        self.as_reader().read_raw()
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_into_raw<T: H5Type + Copy>(&self, buffer: &mut [T]) -> Result<usize> {
        self.as_reader().read_into_raw(buffer)
    }

    /// Reads a dataset/attribute into a 1-dimensional array.
    ///
    /// The dataset/attribute must be 1-dimensional.
    pub fn read_1d<T: H5Type>(&self) -> Result<Array1<T>> {
        self.as_reader().read_1d()
    }

    /// Reads the given `slice` of the dataset into a 1-dimensional array.
    /// The slice must yield a 1-dimensional result.
    pub fn read_slice_1d<T, S>(&self, selection: S) -> Result<Array1<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_reader().read_slice_1d(selection)
    }

    /// Reads a dataset/attribute into a 2-dimensional array.
    ///
    /// The dataset/attribute must be 2-dimensional.
    pub fn read_2d<T: H5Type>(&self) -> Result<Array2<T>> {
        self.as_reader().read_2d()
    }

    /// Reads the given `slice` of the dataset into a 2-dimensional array.
    /// The slice must yield a 2-dimensional result.
    pub fn read_slice_2d<T, S>(&self, selection: S) -> Result<Array2<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_reader().read_slice_2d(selection)
    }

    /// Reads a dataset/attribute into an array with dynamic number of dimensions.
    pub fn read_dyn<T: H5Type>(&self) -> Result<ArrayD<T>> {
        self.as_reader().read_dyn()
    }

    /// Reads a slice of an n-dimensional array.
    /// If the dimensionality `D` has a fixed number of dimensions, it must match the dimensionality of
    /// the slice, after singleton dimensions are dropped.
    /// Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn read_slice<T, S, D>(&self, selection: S) -> Result<Array<T, D>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        self.as_reader().read_slice(selection)
    }

    /// Reads a scalar dataset/attribute.
    pub fn read_scalar<T: H5Type>(&self) -> Result<T> {
        self.as_reader().read_scalar()
    }

    /// Writes an n-dimensional array view into a dataset/attribute.
    ///
    /// The shape of the view must match the shape of the dataset/attribute exactly.
    /// The input argument must be convertible to an array view (this includes slices).
    pub fn write<'b, A, T, D>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        D: ndarray::Dimension,
    {
        self.as_writer().write(arr)
    }

    /// Writes a 1-dimensional array view into a dataset/attribute in memory order.
    ///
    /// The number of elements in the view must match the number of elements in the
    /// destination dataset/attribute. The input argument must be convertible to a
    /// 1-dimensional array view (this includes slices).
    pub fn write_raw<'b, A, T>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView1<'b, T>>,
        T: H5Type,
    {
        self.as_writer().write_raw(arr)
    }

    /// Writes all data from the array `arr` into the given `slice` of the target dataset.
    /// The shape of `arr` must match the shape the set of elements included in the slice.
    /// If the array has a fixed number of dimensions, it must match the dimensionality of
    /// dataset. Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn write_slice<'b, A, T, S, D>(&self, arr: A, selection: S) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        self.as_writer().write_slice(arr, selection)
    }

    /// Writes a scalar dataset/attribute.
    pub fn write_scalar<T: H5Type>(&self, val: &T) -> Result<()> {
        self.as_writer().write_scalar(val)
    }
}

#[cfg(test)]
pub mod tests {
    use ndarray::{arr1, arr2, s};

    use crate::internal_prelude::*;

    /// Every failure below is caught in Rust before HDF5 is called, so none of them carries an
    /// HDF5 error stack. If a check is dropped, HDF5 fails later and this catches it.
    #[track_caller]
    fn assert_is_internal(err: &Error) {
        assert!(err.stack().is_none(), "expected a Rust-side error, got an HDF5 stack: {err:?}");
    }

    /// Reading with the wrong dimensionality.
    #[test]
    pub fn test_read_ndim_mismatch() {
        with_tmp_file(|file| {
            let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
            ds.write(&arr2(&[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])).unwrap();

            let err = ds.read_1d::<i32>().unwrap_err();
            assert_eq!(err.to_string(), "ndim mismatch: expected 1, got 2");
            assert_is_internal(&err);

            // the same container logic backs attributes
            let attr = ds.new_attr::<i32>().shape([2, 2]).create("a").unwrap();
            let err = attr.read_1d::<i32>().unwrap_err();
            assert_eq!(err.to_string(), "ndim mismatch: expected 1, got 2");
            assert_is_internal(&err);

            // matching read
            assert_eq!(ds.read_2d::<i32>().unwrap().dim(), (4, 3));
        })
    }

    /// Reading a non-scalar as a scalar, and writing a scalar to a non-scalar.
    #[test]
    pub fn test_scalar_ndim_mismatch() {
        with_tmp_file(|file| {
            let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
            let err = ds.read_scalar::<i32>().unwrap_err();
            assert_eq!(err.to_string(), "ndim mismatch: expected scalar, got 2");
            assert_is_internal(&err);

            let err = ds.write_scalar(&1i32).unwrap_err();
            assert_eq!(err.to_string(), "ndim mismatch: expected scalar, got 2");
            assert_is_internal(&err);

            let scalar = file.new_dataset::<i32>().shape(()).create("s").unwrap();
            scalar.write_scalar(&42i32).unwrap();
            assert_eq!(scalar.read_scalar::<i32>().unwrap(), 42);
        })
    }

    /// A null dataspace has no dimensions and no element, so there is no scalar to read.
    #[test]
    pub fn test_read_scalar_null_dataspace() {
        use hdf5_types::VarLenUnicode;

        with_tmp_file(|file| {
            let ds = file.new_dataset::<u64>().shape(Extents::Null).create("d").unwrap();
            let err = ds.read_scalar::<u64>().unwrap_err();
            assert_eq!(err.to_string(), "trying to read a non-scalar using a scalar method");
            assert_is_internal(&err);

            let attr = file.new_attr::<VarLenUnicode>().shape(Extents::Null).create("a").unwrap();
            let err = attr.read_scalar::<VarLenUnicode>().unwrap_err();
            assert_eq!(err.to_string(), "trying to read a non-scalar using a scalar method");
            assert_is_internal(&err);

            // nothing to read, as before
            assert!(ds.read_raw::<u64>().unwrap().is_empty());
            assert!(attr.read_raw::<VarLenUnicode>().unwrap().is_empty());
        })
    }

    /// A shape whose number of elements overflows, which HDF5 stores and counts as 0 or as
    /// some other number.
    #[test]
    pub fn test_element_count_overflow() {
        use hdf5_sys::h5d::H5Dcreate2;
        use hdf5_sys::h5p::{H5Pcreate, H5Pset_chunk};
        use hdf5_sys::h5s::H5Screate_simple;
        use ndarray::{Array4, Ix4, IxDyn};

        fn create(file: &File, name: &str, dims: [hsize_t; 4]) -> Dataset {
            let name = to_cstring(name).unwrap();
            let dtype = Datatype::from_type::<u8>().unwrap();
            h5lock!({
                let space = Dataspace::from_id(H5Screate_simple(4, dims.as_ptr(), dims.as_ptr()));
                let dcpl = PropertyList::from_id(H5Pcreate(*crate::globals::H5P_DATASET_CREATE));
                let (space, dcpl) = (space.unwrap(), dcpl.unwrap());
                let chunk: [hsize_t; 4] = [1, 1, 1, 2];
                assert!(H5Pset_chunk(dcpl.id(), 4, chunk.as_ptr()) >= 0);
                Dataset::from_id(H5Dcreate2(
                    file.id(),
                    name.as_ptr(),
                    dtype.id(),
                    space.id(),
                    H5P_DEFAULT,
                    dcpl.id(),
                    H5P_DEFAULT,
                ))
                .unwrap()
            })
        }

        with_tmp_file(|file| {
            // 2^64 elements, counted as 0, and 2^64 + 2^48, counted as 2^48
            let (zero, wrapped) = ([1 << 16; 4], [1 << 16, 1 << 16, 1 << 16, (1 << 16) + 1]);
            for (name, dims) in [("zero", zero), ("wrapped", wrapped)] {
                let ds = create(&file, name, dims);
                let shape = ds.shape();
                assert_eq!(shape, dims.map(|dim| dim as usize));

                let msg = format!("Number of elements in shape {shape:?} overflows usize");
                let err = ds.size().unwrap_err();
                assert_eq!(err.to_string(), msg);
                assert_is_internal(&err);
                let err = ds.read_slice::<u8, _, Ix4>(s![.., .., .., ..]).unwrap_err();
                assert_eq!(err.to_string(), msg);
                assert_is_internal(&err);
                let err = ds.read_slice::<u8, _, IxDyn>(s![.., .., .., ..]).unwrap_err();
                assert_eq!(err.to_string(), msg);
                let err = ds.read_raw::<u8>().unwrap_err();
                assert_eq!(err.to_string(), msg);
                assert_is_internal(&err);
                assert!(ds.read_dyn::<u8>().is_err());
                let err = ds.read_into_raw(&mut [0_u8; 8]).unwrap_err();
                assert_eq!(err.to_string(), msg);
                let err = ds.write_raw(&[0_u8; 2]).unwrap_err();
                assert_eq!(err.to_string(), msg);
                let ones = Array4::<u8>::ones((1, 1, 3, 2));
                let err = ds.write_slice(&ones, s![.., .., .., ..]).unwrap_err();
                assert_eq!(err.to_string(), msg);
            }

            // a dimension of length zero leaves no elements, whatever the other ones are
            let ds = create(&file, "empty", [1 << 16, 1 << 16, 0, 1 << 16]);
            assert_eq!(ds.size().unwrap(), 0);
            assert!(ds.read_raw::<u8>().unwrap().is_empty());
            assert_eq!(
                ds.read_slice::<u8, _, Ix4>(s![..2, ..2, .., ..2]).unwrap().dim(),
                (2, 2, 0, 2)
            );
        })
    }

    /// Writing an array whose shape does not match the destination.
    #[test]
    pub fn test_write_shape_mismatch() {
        with_tmp_file(|file| {
            let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
            let err = ds.write(&arr1(&[1i32, 2, 3])).unwrap_err();
            assert_eq!(
                err.to_string(),
                "shape mismatch when writing: memory = [3], destination = [4, 3]"
            );
            assert_is_internal(&err);

            // correctly shaped write
            ds.write(&arr2(&[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])).unwrap();
        })
    }

    /// Selecting outside the extents of the container.
    #[test]
    pub fn test_selection_out_of_bounds() {
        with_tmp_file(|file| {
            let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
            let err = ds.read_slice_1d::<i32, _>(s![99, ..]).unwrap_err();
            assert_eq!(err.to_string(), "Index 99 out of bounds for axis 0 with size 4");
            assert_is_internal(&err);

            let err = ds.write_slice(&arr1(&[1i32, 2, 3]), s![99, ..]).unwrap_err();
            assert_eq!(err.to_string(), "Index 99 out of bounds for axis 0 with size 4");
            assert_is_internal(&err);

            // in-bounds selection
            assert_eq!(ds.read_slice_1d::<i32, _>(s![3, ..]).unwrap().len(), 3);
        })
    }

    /// Reading as a type with no conversion path from the stored type.
    #[test]
    pub fn test_no_conversion_path() {
        with_tmp_file(|file| {
            let ds =
                file.new_dataset::<hdf5_types::FixedAscii<8>>().shape([2]).create("s").unwrap();
            let err = ds.read_1d::<i32>().unwrap_err();
            assert_eq!(
                err.to_string(),
                "no conversion paths found from '<HDF5 datatype: string (len 8)>' to '<HDF5 datatype: int32>'"
            );
            assert_is_internal(&err);
        })
    }

    /// Demanding a stricter conversion than the types allow.
    #[test]
    pub fn test_conversion_level_too_strict() {
        with_tmp_file(|file| {
            let ds = file.new_dataset::<i32>().shape([2]).create("d").unwrap();
            ds.write(&arr1(&[1i32, 2])).unwrap();

            // i32 -> i64 is a hard conversion, so demanding no-op must fail
            let err = ds.as_reader().no_convert().read_1d::<i64>().unwrap_err();
            assert_eq!(
                err.to_string(),
                "Cannot convert from int32 to int64, required conversion no-op; available: hard"
            );
            assert_is_internal(&err);

            // the default (soft) allows it, and no-op is fine for the exact type
            assert_eq!(ds.read_1d::<i64>().unwrap(), arr1(&[1i64, 2]));
            assert_eq!(ds.as_reader().no_convert().read_1d::<i32>().unwrap(), arr1(&[1i32, 2]));
        })
    }
}
