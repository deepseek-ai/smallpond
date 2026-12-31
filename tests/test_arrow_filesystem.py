import os
import tempfile
import unittest
from uuid import uuid4

import fsspec
import pyarrow as arrow
import pyarrow.parquet as parquet

from smallpond.io.arrow import dump_to_parquet_files


class TestArrowFileSystem(unittest.TestCase):
    def test_dump_to_memory_filesystem(self):
        fs = fsspec.filesystem("memory")
        schema = arrow.schema([("number", arrow.int64())], metadata={b"test": b"filesystem"})
        for values in ([1, 2], []):
            with self.subTest(values=values):
                output_dir = f"memory://smallpond-{uuid4().hex}"
                fs.makedirs(output_dir)
                try:
                    table = arrow.Table.from_arrays([arrow.array(values, type=arrow.int64())], schema=schema)
                    self.assertTrue(dump_to_parquet_files(table, output_dir, filesystem=fs, max_workers=1))
                    output_file = f"{output_dir}/data-0.parquet"
                    self.assertTrue(fs.exists(output_file))
                    with fs.open(output_file, "rb") as source:
                        actual = parquet.read_table(source)
                    self.assertTrue(table.equals(actual, check_metadata=True))
                finally:
                    fs.rm(output_dir, recursive=True)

    def test_dump_empty_table_to_local_filesystem(self):
        table = arrow.table({"number": arrow.array([], type=arrow.int64())})
        with tempfile.TemporaryDirectory() as output_dir:
            self.assertTrue(dump_to_parquet_files(table, output_dir))
            actual = parquet.read_table(os.path.join(output_dir, "data-0.parquet"))
            self.assertTrue(table.equals(actual, check_metadata=True))
