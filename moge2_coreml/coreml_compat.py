"""Compatibility shim for numpy 2.5 + coremltools 9.0 (allows torch conversion with uv.lock).

The torch frontend _cast in coremltools 9.0 converts shape-(1,) constants using int(ndarray),
which numpy 2.5 rejects as scalar conversion of ndim>0 arrays. This routes via .item() without changing values.
"""


def patch_coremltools_cast():
    import numpy as np
    from coremltools.converters.mil.frontend.torch import ops
    from coremltools.converters.mil.mil import Builder as mb
    if getattr(ops, "_moge2_cast_patched", False):
        return
    original = ops._cast

    def _cast(context, node, dtype, dtype_name):
        inputs = ops._get_inputs(context, node, expected=1)
        x = inputs[0]
        if x.can_be_folded_to_const() and not isinstance(x.val, dtype):
            val = np.asarray(x.val)
            if val.ndim > 0 and val.size == 1:
                context.add(mb.const(val=dtype(val.reshape(()).item()), name=node.name), node.name)
                return
        return original(context, node, dtype, dtype_name)

    ops._cast = _cast
    ops._moge2_cast_patched = True
