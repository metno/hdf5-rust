use hdf5::{Extents, File, types::VarLenUnicode};
use hdf5_metno as hdf5;

mod common;
use self::common::util::new_in_memory_file;

#[test]
fn read_scalar_on_null_dataspace() -> hdf5::Result<()> {
    let f = new_in_memory_file()?;
    let a = f.new_attr::<i64>().shape(Extents::Null).create("a")?;
    a.read_scalar::<i64>().unwrap_err();
    let b = f.new_attr::<VarLenUnicode>().shape(Extents::Null).create("b")?;
    b.read_scalar::<VarLenUnicode>().unwrap_err();
    Ok(())
}
