"""Convert a complete, zero-based, rectangular bin export to a die grid."""
import numpy as np

def to_map(table,shape,codes):
    if table.duplicated(['row','col']).any():
        raise ValueError('Resolve duplicate tests before conversion')
    for axis,limit in zip(['row','col'],shape):
        values=table[axis]
        if values.isna().any() or not values.isin(range(limit)).all():
            raise ValueError('Verify coordinate bounds and indexing')
    if len(table)!=shape[0]*shape[1]:
        raise ValueError('Missing positions require explicit handling')
    bins=table['bin'].map(codes)
    if not bins.isin([0,1,2]).all():
        raise ValueError('Unmapped or invalid bin')
    grid=np.zeros(shape,dtype=np.uint8)
    grid[table.row.astype(int),table.col.astype(int)]=bins
    return grid
