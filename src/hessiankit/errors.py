"""Errors raised by hessiankit."""


class HessiankitError(Exception):
    """Base class for every error hessiankit raises."""


class UnsupportedLayerError(HessiankitError):
    """No rule covers a layer's type or its input shape."""


class CaptureError(HessiankitError):
    """A requested layer could not be captured.

    The layer is missing from the model, runs other than once in the forward pass, shares
    its parameters with another layer, or is not reached by the output. Also raised when
    the model returns something other than a tensor.
    """


class FunctionalReuseError(CaptureError):
    """Autograd's gradient for a layer differs from the one built from the captured tensors."""


class FactorError(HessiankitError):
    """Factor, mask or weight shapes are inconsistent, or KFAC got negative signs."""
