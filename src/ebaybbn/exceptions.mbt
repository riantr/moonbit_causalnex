///| Exceptions raised by the Bayesian Belief Network framework.
///
///| The Python original raises exceptions; MoonBit has none, so the errors are
///| modelled as an enum that callers match on (or turn into a `Result`).

///| Raised when a graph is queried with a variable that is not part of it.
pub(all) enum VariableNotInGraphError {
  VariableNotInGraphError(String)
}

///| Raised when a BBN is queried with a value that is not within the domain of
///| the queried variable.
pub(all) enum VariableValueNotInDomainError {
  VariableValueNotInDomainError(String)
}

///| Raised if the graph verification method fails.
pub(all) enum InvalidGraphException {
  InvalidGraphException(String)
}

///| Raised if a sample is invalid.
pub(all) enum InvalidSampleException {
  InvalidSampleException(String)
}

///| Raised if the user tries to set the inference method to an unknown string.
pub(all) enum InvalidInferenceMethod {
  InvalidInferenceMethod(String)
}

///| Raised when the inference method is `sample_db` and there are not enough
///| pre-generated samples.
pub(all) enum InsufficientSamplesException {
  InsufficientSamplesException(String)
}

///| Raised when the inference method is `sample_db` and the sample database is
///| empty.
pub(all) enum NoSamplesInDB {
  NoSamplesInDB(String)
}

///| Raised when samples are generated with an inference method that is not
///| `sample_db`.
pub(all) enum IncorrectInferenceMethodError {
  IncorrectInferenceMethodError(String)
}

///| The error type returned by the fallible operations of this package.
pub(all) enum BbnError {
  VariableNotInGraph(VariableNotInGraphError)
  VariableValueNotInDomain(VariableValueNotInDomainError)
  ///| Raised when a value of an unexpected type is handed to `make_key`.
  UnexpectedType(String)
}

///| A human readable message for the error.
pub fn BbnError::message(self : BbnError) -> String {
  match self {
    VariableNotInGraph(VariableNotInGraphError(m)) => m
    VariableValueNotInDomain(VariableValueNotInDomainError(m)) => m
    UnexpectedType(m) => m
  }
}
