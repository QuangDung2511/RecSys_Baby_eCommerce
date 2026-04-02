import gc
import ctypes
import re
import polars as pl

def clean_ram():
    """Forces the system to release unallocated memory back to the OS"""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except:
        pass

def extract_milk_step_expr():
    """Hàm trích xuất Step (1,2,3...) từ Description tối ưu cho Polars"""
    def _extract(val):
        if val is None: return -1
        val = str(val).lower()
        if "số 0" in val or "so 0" in val: return 0
        if "số 9" in val or "so 9" in val: return 9 
        match = re.search(r'(số|step|stage|level|bước)\s*(\d+)', val)
        if match: return int(match.group(2))
        if "sữa" in val or "milk" in val:
            match_end = re.search(r'\s(\d+)(\s|$)', val)
            if match_end: return int(match_end.group(1))
        return -1
    return pl.col("category").map_elements(_extract, return_dtype=pl.Int32)

def reduce_mem_usage(df):
    """Giảm dung lượng bộ nhớ cho Polars dataframe"""
    cols = df.columns
    for col in cols:
        dtype = df[col].dtype
        if dtype == pl.Int64:
            df = df.with_columns(pl.col(col).cast(pl.Int32))
        elif dtype == pl.Float64:
            df = df.with_columns(pl.col(col).cast(pl.Float32))
    return df
