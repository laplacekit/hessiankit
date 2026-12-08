"""Errors raised by hessiankit."""


class HessiankitError(Exception):
    """Base class for every error hessiankit raises."""


class ConfigurationError(HessiankitError, ValueError):
    """An option or argument has a value that is not allowed.

    An unknown `Literal` option, a number out of range, an empty iterable of batches, a
    batch that is not a tuple of 2 or 3, an option that only applies together with another
    one. Also a `ValueError`, so `except ValueError` catches it.
    """


class ArgumentTypeError(HessiankitError, TypeError):
    """An argument has the wrong type: a likelihood class instead of an instance, say.

    Also a `TypeError`, so `except TypeError` catches it.
    """


class UnsupportedLayerError(HessiankitError):
    """A layer path names no module, or no rule covers the layer's type or its input shape."""


class CaptureError(HessiankitError):
    """A requested layer could not be captured.

    The layer runs other than once in the forward pass, shares its parameters with another
    requested layer, gets an input with a different batch size than the output, or is not
    reached by the output. Also raised when the model returns something other than a tensor.
    """


class FunctionalReuseError(CaptureError):
    """Autograd's gradient for a layer differs from the one built from the captured tensors.

    The layer's parameters are used outside its call, or its rule is wrong.
    """


class FactorError(HessiankitError):
    """Factor, mask or weight shapes are inconsistent, or the values can't be used.

    KFAC got negative signs, or a block given to `low_rank` holds NaN or inf.
    """


class HessiankitWarning(UserWarning):
    """A result that is computed as asked but is likely not what was meant.

    `kfac`, `diagonal`, `estimate` and `compute` warn when some module of the model is in
    training mode. `kfac` (on the first batch) and `compute` (on its batch) warn when a
    given reduce form's output gradients cancel over a layer's positions; `kfac` also warns
    when `form="auto"` decides a layer's form on a first batch
    whose output gradients at that layer are all zero (or whose weights are).
    """
