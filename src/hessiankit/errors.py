"""Errors raised by hessiankit."""


class HessiankitError(Exception):
    """Base class for every error hessiankit raises."""


class UnsupportedLayerError(HessiankitError):
    """A layer path names no module, or no rule covers the layer's type or its input shape."""


class CaptureError(HessiankitError):
    """A requested layer could not be captured.

    The layer runs other than once in the forward pass, shares its parameters with another
    requested layer, sees a different batch size than the output, or is not reached by the
    output. Also raised when the model returns something other than a tensor.
    """


class FunctionalReuseError(CaptureError):
    """Autograd's gradient for a layer differs from the one built from the captured tensors.

    The layer's parameters are used outside its call, or its rule is wrong.
    """


class FactorError(HessiankitError):
    """Factor, mask or weight shapes are inconsistent, or KFAC got negative signs."""


class HessiankitWarning(UserWarning):
    """A result that is computed as asked but is likely not what was meant.

    `kfac` warns when the reduce form's output gradients cancel over a layer's positions.
    """
