use hdf5::plist::dataset_create::FillTime;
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

#[test]
fn unwritten_chunks_fill_time_never_no_data() -> hdf5::Result<()> {
    let f = new_in_memory_file()?;

    // Fail on creating dataset where dataset would contain garbage afterwars
    f.new_dataset::<u64>().chunk(64).shape(512).fill_time(FillTime::Never).create("d").unwrap_err();
    // Succeed if specifying data
    let _ = f
        .new_dataset_builder()
        .chunk(64)
        .fill_time(FillTime::Never)
        .with_data(&vec![0_u64; 512])
        .create("d")?;
    Ok(())
}
