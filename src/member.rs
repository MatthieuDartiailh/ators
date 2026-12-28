/*-----------------------------------------------------------------------------
| Copyright (c) 2025-2026, Ators contributors, see git history for details
|
| Distributed under the terms of the Modified BSD License.
|
| The full license is in the file LICENSE, distributed with this software.
|----------------------------------------------------------------------------*/
/// Core descriptor class defining Ators members and related utilities.
use crate::{
    class::base::{
        AtorsBase, ReplaceSlotOutcome, get_slot, get_slot_owned, is_frozen, notify_member_change,
        replace_slot, set_slot,
    },
    observers::ChangeKind,
    validators::{Coercer, TypeValidator, Validator, ValueValidator},
};
use pyo3::{
    Borrowed, Bound, FromPyObject, IntoPyObjectExt, Py, PyAny, PyRef, PyRefMut, PyResult, Python,
    intern, pyclass, pymethods,
    types::{
        PyAnyMethods, PyDict, PyDictMethods, PyGenericAlias, PyListMethods, PyModuleMethods,
        PyString, PyTuple, PyType,
    },
};
use std::{
    clone::Clone,
    collections::{HashMap, HashSet},
};

use crate::utils::err_with_cause;

mod default;
mod delattr;
mod getattr;
mod setattr;
pub use default::DefaultBehavior;
pub use delattr::DelattrBehavior;
pub use getattr::{PostGetattrBehavior, PreGetattrBehavior};
pub use setattr::{PostSetattrBehavior, PreSetattrBehavior};

/// Helper function to clone the metadata dictionary of a member when cloning
/// the member itself. This is necessary to ensure that the metadata is properly
/// cloned when a member is cloned, since the metadata can contain arbitrary
/// Python objects that need to be cloned as well.
fn clone_metadata(
    metadata: &Option<HashMap<String, Py<PyAny>>>,
) -> Option<HashMap<String, Py<PyAny>>> {
    Python::attach(|py| {
        metadata.as_ref().map(|hm| {
            hm.iter()
                .map(|(k, v)| (k.clone(), v.clone_ref(py)))
                .collect()
        })
    })
}

/// Helper class to generate a callable from a list of module names.
///
/// Used for forward reference environment creation.
#[pyclass(module = "ators._ators", frozen)]
struct ForwardRefEnvironmentCallable {
    names: Vec<Py<PyString>>,
}

#[pymethods]
impl ForwardRefEnvironmentCallable {
    pub fn __call__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for name in &self.names {
            let name_bound = name.bind(py);
            let module = py.import(name_bound)?;
            for (key, value) in module.dict().iter() {
                dict.set_item(key, value)
                    .expect("Setting item in dict cannot fail when key is known to be a string.");
            }
        }
        Ok(dict)
    }
}

/// A Python descriptor that defines a member of an Ators class.
#[pyclass(module = "ators._ators", frozen, get_all)]
#[derive(Debug)]
pub struct Member {
    name: String,
    slot_index: u8,
    // All attributes below are frozen enums so they cannot be modified at runtime
    // and we can safely return clones of them.
    pre_getattr: PreGetattrBehavior,
    post_getattr: PostGetattrBehavior,
    pre_setattr: PreSetattrBehavior,
    post_setattr: PostSetattrBehavior,
    delattr: DelattrBehavior,
    default: DefaultBehavior,
    validator: Validator,
    // Optional metadata dictionary that can be used to store arbitrary information
    // about the member.
    metadata: Option<HashMap<String, Py<PyAny>>>,
    /// Whether this member participates in `__init__`.
    /// Defaults to `True` for public names (not starting with `_`) and
    /// `False` for private names, unless explicitly overridden via `member(init=...)`.
    pub init: bool,
    /// Whether this member's value is included in the pickle state.
    /// Resolved at class creation time from the class-level `PicklePolicy` or from an
    /// explicit `member().pickle(...)` call.
    pub pickle: bool,
    /// Whether the pickle behavior was explicitly configured by the user
    /// through `member().pickle(...)`.
    pub pickle_explicit: bool,
}

impl Member {
    pub fn clone_with_index(&self, new_index: u8) -> Self {
        Member {
            name: self.name.clone(),
            slot_index: new_index,
            pre_getattr: self.pre_getattr.clone(),
            post_getattr: self.post_getattr.clone(),
            pre_setattr: self.pre_setattr.clone(),
            post_setattr: self.post_setattr.clone(),
            delattr: self.delattr.clone(),
            default: self.default.clone(),
            validator: self.validator.clone(),
            metadata: clone_metadata(&self.metadata),
            init: self.init,
            pickle: self.pickle,
            pickle_explicit: self.pickle_explicit,
        }
    }

    pub fn clone_with_pickle(&self, new_pickle: bool) -> Self {
        Member {
            name: self.name.clone(),
            slot_index: self.slot_index,
            pre_getattr: self.pre_getattr.clone(),
            post_getattr: self.post_getattr.clone(),
            pre_setattr: self.pre_setattr.clone(),
            post_setattr: self.post_setattr.clone(),
            delattr: self.delattr.clone(),
            default: self.default.clone(),
            validator: self.validator.clone(),
            metadata: clone_metadata(&self.metadata),
            init: self.init,
            pickle: new_pickle,
            pickle_explicit: self.pickle_explicit,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn index(&self) -> u8 {
        self.slot_index
    }

    pub fn metadata(&self) -> &Option<HashMap<String, Py<PyAny>>> {
        &self.metadata
    }

    pub fn validator(&self) -> &Validator {
        &self.validator
    }

    pub fn has_default(&self) -> bool {
        !matches!(self.default, DefaultBehavior::NoDefault {})
    }

    pub fn with_owner(&self, py: Python<'_>, owner: &Bound<'_, PyAny>) -> Self {
        Member {
            name: self.name.clone(),
            slot_index: self.slot_index,
            pre_getattr: self.pre_getattr.clone(),
            post_getattr: self.post_getattr.clone(),
            pre_setattr: self.pre_setattr.clone(),
            post_setattr: self.post_setattr.clone(),
            delattr: self.delattr.clone(),
            default: self.default.clone(),
            validator: self.validator.with_owner(py, owner),
            metadata: clone_metadata(&self.metadata),
            init: self.init,
            pickle: self.pickle,
            pickle_explicit: self.pickle_explicit,
        }
    }
}

/// Helper function to apply the initial value coercer for a member if it exists.
pub fn member_coerce_init<'py>(
    member: &Bound<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    value: &Bound<'py, PyAny>,
) -> Option<PyResult<Bound<'py, PyAny>>> {
    let mb = member.get();
    mb.validator.init_coercer.as_ref().map(|c| {
        c.coerce_value(
            true,
            &mb.validator.type_validator,
            Some(mb.name()),
            Some(object),
            value,
        )
    })
}

// Get helpers (cold path to improve main branch performance)

#[cold]
fn default_get_failed<'py>(
    py: Python<'py>,
    member: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    err: pyo3::PyErr,
) -> PyResult<pyo3::PyErr> {
    Ok(err_with_cause(
        py,
        pyo3::PyErr::from_type(
            err.get_type(py),
            format!(
                "Failed to get default value for member '{}' of {}",
                member.name,
                object.repr()?,
            ),
        ),
        err,
    ))
}

#[cold]
fn default_validate_failed<'py>(
    py: Python<'py>,
    member: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    err: pyo3::PyErr,
) -> PyResult<pyo3::PyErr> {
    Ok(err_with_cause(
        py,
        pyo3::PyErr::from_type(
            err.get_type(py),
            format!(
                "Failed to validate default value for member '{}' of {}",
                member.name,
                object.repr()?,
            ),
        ),
        err,
    ))
}

#[inline]
fn get_or_create_value<'py>(
    member: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = object.py();
    match get_slot_owned(object, member.slot_index) {
        Some(value) => Ok(value.into_bound(py)),
        None => create_default_value(member, object),
    }
}

#[cold]
fn create_default_value<'py>(
    member: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = object.py();
    let default = match member.default.default(member, object) {
        Ok(value) => value,
        Err(err) => return Err(default_get_failed(py, member, object, err)?),
    };
    let new = match member
        .validator
        .validate(Some(&member.name), Some(object), &default)
    {
        Ok(value) => value,
        Err(err) => return Err(default_validate_failed(py, member, object, err)?),
    };
    set_slot(object, member.slot_index, &new);
    Ok(new)
}

/// Cold path: called when cast to AtorsBase fails. Returns self (the descriptor)
/// if object is None (class-level access), otherwise re-raises the cast error.
#[cold]
fn try_get_descriptor<'py>(
    self_: PyRef<'py, Member>,
    object: &Bound<'py, PyAny>,
    cast_err: pyo3::CastError<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    if object.is_none() {
        return self_.into_bound_py_any(object.py());
    }
    Err(cast_err.into())
}

/// Cold path: runs pre_get hook (only called when pre_getattr is not noop).
#[cold]
fn run_pre_get<'py>(self_: &PyRef<'py, Member>, object: &Bound<'py, AtorsBase>) -> PyResult<()> {
    let py = object.py();
    match self_.pre_getattr.pre_get(self_, object) {
        Ok(()) => Ok(()),
        Err(err) => Err(err_with_cause(
            py,
            pyo3::PyErr::from_type(
                err.get_type(py),
                format!(
                    "pre-get failed for member '{}' of {}",
                    self_.name,
                    object.repr()?,
                ),
            ),
            err,
        )),
    }
}

// Set helpers (cold path to improve main branch performance)

/// Cold path: runs post_get hook (only called when post_getattr is not noop).
#[cold]
fn run_post_get<'py>(
    self_: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    value: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let py = object.py();
    match self_.post_getattr.post_get(self_, object, value) {
        Ok(()) => Ok(()),
        Err(err) => Err(err_with_cause(
            py,
            pyo3::PyErr::from_type(
                err.get_type(py),
                format!(
                    "post-get failed for member '{}' of {}",
                    self_.name,
                    object.repr()?,
                ),
            ),
            err,
        )),
    }
}

// Cold path: runs pre_set hook (only called when pre_setattr is not noop).
#[cold]
fn run_pre_set<'py>(self_: &PyRef<'py, Member>, object: &Bound<'py, AtorsBase>) -> PyResult<()> {
    let py = object.py();
    let current = get_slot(object, self_.slot_index);
    match self_.pre_setattr.pre_set(self_, object, &current) {
        Ok(()) => Ok(()),
        Err(err) => {
            // Frozen takes precedence: report it when the object was frozen at call-time.
            if is_frozen(object) {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Cannot modify {} which is frozen.",
                    object.repr()?,
                )));
            }
            Err(err_with_cause(
                py,
                pyo3::PyErr::from_type(
                    err.get_type(py),
                    format!(
                        "pre-set failed for member '{}' of {}",
                        self_.name,
                        object.repr()?,
                    ),
                ),
                err,
            ))
        }
    }
}

#[cold]
fn validate_set_failed<'py>(
    py: Python<'py>,
    member: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    err: pyo3::PyErr,
) -> PyResult<pyo3::PyErr> {
    // Frozen takes precedence: report it when the object was frozen at call-time.
    if is_frozen(object) {
        return Ok(pyo3::exceptions::PyTypeError::new_err(format!(
            "Cannot modify {} which is frozen.",
            object.repr()?,
        )));
    }
    // Union failures originate from a grouped validator error. Preserve that
    // group as the cause while keeping the public member error consistent.
    if err.is_instance_of::<pyo3::exceptions::PyBaseExceptionGroup>(py) {
        return Ok(err_with_cause(
            py,
            pyo3::exceptions::PyTypeError::new_err(format!(
                "Validation failed for member '{}' of {}",
                member.name,
                object.repr()?,
            )),
            err,
        ));
    }
    Ok(err_with_cause(
        py,
        pyo3::PyErr::from_type(
            err.get_type(py),
            format!(
                "Validation failed for member '{}' of {}",
                member.name,
                object.repr()?,
            ),
        ),
        err,
    ))
}

/// Cold path: runs post_set hook (only called when post_setattr is not noop).
#[cold]
fn run_post_set<'py>(
    self_: &PyRef<'py, Member>,
    object: &Bound<'py, AtorsBase>,
    old: &Option<&Py<PyAny>>,
    new: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let py = object.py();
    match self_.post_setattr.post_set(self_, object, old, new) {
        Ok(()) => Ok(()),
        Err(err) => Err(err_with_cause(
            py,
            pyo3::PyErr::from_type(
                err.get_type(py),
                format!(
                    "post-set failed for member '{}' of {}",
                    self_.name,
                    object.repr()?,
                ),
            ),
            err,
        )),
    }
}

#[pymethods]
impl Member {
    pub fn __get__<'py>(
        self_: PyRef<'py, Self>,
        object: &Bound<'py, PyAny>,
        _t: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let object = match object.cast::<AtorsBase>() {
            Ok(obj) => obj,
            Err(cast_err) => return try_get_descriptor(self_, object, cast_err),
        };

        if !self_.pre_getattr.is_noop() {
            run_pre_get(&self_, object)?;
        }

        let value = get_or_create_value(&self_, object)?;

        if !self_.post_getattr.is_noop() {
            run_post_get(&self_, object, &value)?;
        }
        Ok(value)
    }

    pub fn __set__<'py>(
        self_: PyRef<'py, Self>,
        object: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let py = self_.py();
        let object = object.cast::<AtorsBase>()?;

        // Only read the current slot value when pre_setattr actually uses it.
        // The frozen check is deferred to replace_slot to avoid an extra
        // critical section acquisition on the hot path.
        if !self_.pre_setattr.is_noop() {
            run_pre_set(&self_, object)?;
        }

        // Validate the new value
        let new = match self_
            .validator
            .validate(Some(&self_.name), Some(object), value)
        {
            Ok(v) => v,
            Err(err) => return Err(validate_set_failed(py, &self_, object, err)?),
        };

        // Atomically check frozen + write slot + capture old value in one
        // critical section. Err(()) means the object was frozen.
        let old_on_write = match replace_slot(object, self_.slot_index, &new) {
            Ok(ReplaceSlotOutcome::Replaced(old)) => Some(old),
            Ok(ReplaceSlotOutcome::Unchanged) => None,
            Err(()) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Cannot modify {} which is frozen.",
                    object.repr()?
                )));
            }
        };

        if let Some(old_on_write) = old_on_write {
            if !self_.post_setattr.is_noop() {
                run_post_set(&self_, object, &old_on_write.as_ref(), &new)?;
            }

            let change_type = if old_on_write.is_some() {
                ChangeKind::Update
            } else {
                ChangeKind::Create
            };
            notify_member_change(
                object,
                &self_.name,
                old_on_write,
                Some(new.unbind()),
                change_type,
            )?;
        }

        Ok(())
    }

    pub fn __delete__<'py>(
        self_: PyRef<'py, Member>,
        object: Bound<'py, PyAny>,
    ) -> pyo3::PyResult<()> {
        let object = object.cast::<AtorsBase>()?;
        self_.delattr.del(&self_, object)
    }

    pub fn __traverse__(&self, visit: pyo3::PyVisit) -> Result<(), pyo3::PyTraverseError> {
        if let Some(m) = &self.metadata {
            for v in m.values() {
                visit.call(v)?
            }
        }
        Ok(())
    }

    // The class is frozen so another mutable object must be involved to
    // create a cycle and as a consequence it is not necessary to implement
    // __clear__

    #[classmethod]
    pub fn __class_getitem__<'py>(
        cls: &Bound<'py, PyType>,
        item: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        // Wrap the subscription item in a tuple for GenericAlias.  Arity
        // validation (exactly 2 args) is deferred to the metaclass so that
        // wrong-arity annotations inside a class body produce a clear error
        // from the annotation-coerce pairing check rather than being silently
        // absorbed by Python 3.14's lazy annotation evaluator.
        let alias_args = match item.cast::<PyTuple>() {
            Ok(t) => t.to_owned(),
            Err(_) => PyTuple::new(py, [item])?,
        };
        Ok(PyGenericAlias::new(py, cls.as_any(), alias_args.as_any())?.into_any())
    }
}

/// Parameter type for `member(default=...)`, distinguishing "not provided"
/// (Missing) from "explicitly provided as any value including `None`" (Value).
pub enum MemberDefaultArg<'py> {
    Missing,
    Value(Bound<'py, PyAny>),
}

impl<'py> FromPyObject<'_, 'py> for MemberDefaultArg<'py> {
    type Error = pyo3::PyErr;
    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        Ok(MemberDefaultArg::Value(ob.to_owned()))
    }
}

#[pyclass(module = "ators._ators", name = "member", from_py_object)]
#[derive(Debug, Default)]
/// Builder class for Member that allows for ergonomic specification of member
/// behavior in the class definition body.
pub struct MemberBuilder {
    // `name` and `slot_index` are public for direct Rust-level access
    pub name: Option<String>,
    pub slot_index: Option<u8>,
    /// User-specified init flag. None means "use the default" (resolved in the metaclass).
    pub init: Option<bool>,
    pre_getattr: Option<PreGetattrBehavior>,
    post_getattr: Option<PostGetattrBehavior>,
    pre_setattr: Option<PreSetattrBehavior>,
    post_setattr: Option<PostSetattrBehavior>,
    delattr: Option<DelattrBehavior>,
    default: Option<DefaultBehavior>,
    type_validator: Option<TypeValidator>,
    value_validators: Option<Vec<ValueValidator>>,
    coerce: Option<Coercer>,
    coerce_init: Option<Coercer>,
    metadata: Option<HashMap<String, Py<PyAny>>>,
    forward_ref_environment_factory: Option<Py<PyAny>>,
    pub pickle: Option<bool>,
    pub pickle_explicit: bool,
    inherit: bool,
    // Only required when building a new member in the metaclass since the owner
    // should be scoped to the original class definition itself and not altered
    // in subclasses.
    pub require_owner: bool,
    multiple_settings: HashMap<String, u8>,
    pending_decorator_methods: HashSet<String>,
}

#[pymethods]
impl MemberBuilder {
    #[new]
    #[allow(private_interfaces)] // MemberDefaultArg is an internal pyo3 extraction type, not a public Rust API
    #[pyo3(signature = (*, init = None, default = MemberDefaultArg::Missing, default_factory = None))]
    pub fn py_new<'py>(
        _py: Python<'py>,
        init: Option<bool>,
        default: MemberDefaultArg<'py>,
        default_factory: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        if !matches!(default, MemberDefaultArg::Missing) && default_factory.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Cannot specify both 'default' and 'default_factory' in member()",
            ));
        }
        let mut builder = MemberBuilder {
            init,
            ..Default::default()
        };
        if let MemberDefaultArg::Value(v) = default {
            if v.cast::<DefaultBehavior>().is_ok() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "'default' only accepts plain values; \
                     use .default(DefaultBehavior.*) for advanced behaviors",
                ));
            }
            builder.default = Some(DefaultBehavior::Static { value: v.unbind() });
        }
        if let Some(factory) = default_factory {
            builder.default = Some(default::call_default_from_factory(factory)?);
        }
        Ok(builder)
    }

    pub fn inherit<'py>(mut self_: PyRefMut<'py, Self>) -> PyResult<PyRefMut<'py, Self>> {
        self_.inherit = true;
        Ok(self_)
    }

    /// Attach arbitrary metadata to this member which can be accessed at runtime.
    #[pyo3(signature = (**tags))]
    pub fn tag<'py>(
        mut self_: PyRefMut<'py, Self>,
        tags: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if self_.metadata.is_none() {
            self_.metadata = Some(HashMap::with_capacity(tags.map(|d| d.len()).unwrap_or(0)));
        }
        if let Some(tags) = tags
            && let Some(d) = &mut self_.metadata
        {
            d.extend(tags.iter().map(|(k, v)| {
                (
                    k.extract()
                        .expect("Tags keys are string by construction making unwrap safe"),
                    v.unbind(),
                )
            }));
        };
        Ok(self_)
    }

    /// Specify a default value or default value factory for this member.
    #[pyo3(
        name = "default",
        signature = (default_behavior = MemberDefaultArg::Missing, *, decorator = None)
    )]
    pub fn py_default<'py>(
        mut self_: PyRefMut<'py, Self>,
        default_behavior: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid default() reservation.",
                ));
            }
            if matches!(default_behavior, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "default(decorator=True) does not accept a default value.",
                ));
            }
            mself.reserve_decorator("default")?;
            return self_.into_bound_py_any(py);
        }
        let MemberDefaultArg::Value(default_behavior) = default_behavior else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "default() requires a value or default(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("default")?;
        if mself.default.is_some() {
            mself
                .multiple_settings
                .entry("default".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        match default_behavior.cast::<DefaultBehavior>() {
            Ok(b) => mself.default = Some(b.as_any().extract()?),
            Err(_) => {
                mself.default = Some(DefaultBehavior::Static {
                    // For mutable containers we will always create a new instance
                    // as part of the validation process so we can use a static value
                    // approach here.
                    value: default_behavior.unbind(),
                })
            }
        }

        self_.into_bound_py_any(py)
    }

    /// Specify a coercer to be applied to values assigned to this member if
    /// type validation fails.
    #[pyo3(signature = (coercer = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn coerce<'py>(
        mut self_: PyRefMut<'py, Self>,
        coercer: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid coerce() reservation.",
                ));
            }
            if matches!(coercer, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "coerce(decorator=True) does not accept a coercer.",
                ));
            }
            mself.reserve_decorator("coerce")?;
            return self_.into_bound_py_any(py);
        }
        mself.ensure_direct_setting_allowed("coerce")?;
        if mself.coerce.is_some() {
            mself
                .multiple_settings
                .entry("coerce".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        match coercer {
            MemberDefaultArg::Missing => mself.coerce = Some(Coercer::TypeInferred {}),
            MemberDefaultArg::Value(c) => {
                if c.is_none() {
                    mself.coerce = Some(Coercer::TypeInferred {});
                } else {
                    // XXX accept a callable directly
                    let bc = c.cast::<Coercer>()?;
                    mself.coerce = Some(bc.as_any().extract()?);
                }
            }
        }
        self_.into_bound_py_any(py)
    }

    /// Specify a coercer to be applied to the initial value of the member
    /// during instance creation.
    #[pyo3(signature = (coercer = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn coerce_init<'py>(
        mut self_: PyRefMut<'py, Self>,
        coercer: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid coerce_init() reservation.",
                ));
            }
            if matches!(coercer, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "coerce_init(decorator=True) does not accept a coercer.",
                ));
            }
            mself.reserve_decorator("coerce_init")?;
            return self_.into_bound_py_any(py);
        }
        mself.ensure_direct_setting_allowed("coerce_init")?;
        if mself.coerce_init.is_some() {
            mself
                .multiple_settings
                .entry("coerce_init".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        match coercer {
            MemberDefaultArg::Missing => mself.coerce_init = Some(Coercer::TypeInferred {}),
            MemberDefaultArg::Value(c) => {
                if c.is_none() {
                    mself.coerce_init = Some(Coercer::TypeInferred {});
                } else {
                    // XXX accept a callable directly
                    let bc = c.cast::<Coercer>()?;
                    mself.coerce_init = Some(bc.as_any().extract()?);
                }
            }
        }
        self_.into_bound_py_any(py)
    }

    #[pyo3(signature = (value_validator = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn append_value_validator<'py>(
        mut self_: PyRefMut<'py, Self>,
        value_validator: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid append_value_validator() reservation.",
                ));
            }
            if matches!(value_validator, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "append_value_validator(decorator=True) does not accept a validator.",
                ));
            }
            mself.reserve_decorator("append_value_validator")?;
            return Ok(self_);
        }
        let MemberDefaultArg::Value(value_validator) = value_validator else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "append_value_validator() requires a validator or \
                 append_value_validator(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("append_value_validator")?;
        let b = value_validator.cast::<ValueValidator>()?;
        if let Some(vv) = &mut mself.value_validators {
            vv.push(b.as_any().extract()?);
        } else {
            mself.value_validators.replace(vec![b.as_any().extract()?]);
        }
        Ok(self_)
    }

    /// Attach or configure the pre-get behavior for this member.
    ///
    /// Accepts a behavior object (or compatible callable) which will be
    /// invoked before attribute access on instances to allow preparation
    /// or short-circuiting of the returned value.
    #[pyo3(signature = (pre_getattr = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn preget<'py>(
        mut self_: PyRefMut<'py, Self>,
        pre_getattr: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid preget() reservation.",
                ));
            }
            if matches!(pre_getattr, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "preget(decorator=True) does not accept a behavior.",
                ));
            }
            mself.reserve_decorator("preget")?;
            return self_.into_bound_py_any(py);
        }
        let MemberDefaultArg::Value(pre_getattr) = pre_getattr else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "preget() requires a behavior or preget(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("preget")?;
        if mself.pre_getattr.is_some() {
            mself
                .multiple_settings
                .entry("preget".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        let b = pre_getattr.cast::<PreGetattrBehavior>()?;
        mself.pre_getattr = Some(b.as_any().extract()?);
        self_.into_bound_py_any(py)
    }

    /// Attach or configure the post-get behavior for this member.
    ///
    /// The provided behavior is called after a value is retrieved from
    /// the instance; it can inspect or transform the value before it is
    /// returned to callers.
    #[pyo3(signature = (post_getattr = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn postget<'py>(
        mut self_: PyRefMut<'py, Self>,
        post_getattr: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid postget() reservation.",
                ));
            }
            if matches!(post_getattr, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "postget(decorator=True) does not accept a behavior.",
                ));
            }
            mself.reserve_decorator("postget")?;
            return self_.into_bound_py_any(py);
        }
        let MemberDefaultArg::Value(post_getattr) = post_getattr else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "postget() requires a behavior or postget(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("postget")?;
        if mself.post_getattr.is_some() {
            mself
                .multiple_settings
                .entry("postget".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        let b = post_getattr.cast::<PostGetattrBehavior>()?;
        mself.post_getattr = Some(b.as_any().extract()?);
        self_.into_bound_py_any(py)
    }

    /// Attach or configure the pre-set behavior for this member.
    ///
    /// The provided behavior will be invoked prior to assigning a new
    /// value to the member, allowing validation or state adjustment.
    #[pyo3(signature = (pre_setattr = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn preset<'py>(
        mut self_: PyRefMut<'py, Self>,
        pre_setattr: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid preset() reservation.",
                ));
            }
            if matches!(pre_setattr, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "preset(decorator=True) does not accept a behavior.",
                ));
            }
            mself.reserve_decorator("preset")?;
            return self_.into_bound_py_any(py);
        }
        let MemberDefaultArg::Value(pre_setattr) = pre_setattr else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "preset() requires a behavior or preset(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("preset")?;
        if mself.pre_setattr.is_some() {
            mself
                .multiple_settings
                .entry("preset".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        let b = pre_setattr.cast::<PreSetattrBehavior>()?;
        mself.pre_setattr = Some(b.as_any().extract()?);
        self_.into_bound_py_any(py)
    }

    /// Mark this member as constant (immutable) and undeletable.
    ///
    /// This convenience method sets a constant `pre_setattr` behavior
    /// and an `Undeletable` `delattr` behavior on the builder.
    pub fn constant<'py>(mut self_: PyRefMut<'py, Self>) -> PyResult<PyRefMut<'py, Self>> {
        {
            let mself = &mut *self_;
            mself.pre_setattr = Some(PreSetattrBehavior::Constant {});
            mself.delattr = Some(DelattrBehavior::Undeletable {});
        }
        Ok(self_)
    }

    /// Attach or configure the post-set behavior for this member.
    ///
    /// The provided behavior is invoked after a successful assignment
    /// and can be used to react to value changes (notifications,
    /// derived updates, etc.).
    #[pyo3(signature = (post_setattr = MemberDefaultArg::Missing, *, decorator = None))]
    pub fn postset<'py>(
        mut self_: PyRefMut<'py, Self>,
        post_setattr: MemberDefaultArg<'py>,
        decorator: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = self_.py();
        let mself = &mut *self_;
        if let Some(decorator) = decorator {
            if !decorator {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "decorator=False is not a valid postset() reservation.",
                ));
            }
            if matches!(post_setattr, MemberDefaultArg::Value(_)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "postset(decorator=True) does not accept a behavior.",
                ));
            }
            mself.reserve_decorator("postset")?;
            return self_.into_bound_py_any(py);
        }
        let MemberDefaultArg::Value(post_setattr) = post_setattr else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "postset() requires a behavior or postset(decorator=True).",
            ));
        };
        mself.ensure_direct_setting_allowed("postset")?;
        if mself.post_setattr.is_some() {
            mself
                .multiple_settings
                .entry("postset".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        let b = post_setattr.cast::<PostSetattrBehavior>()?;
        mself.post_setattr = Some(b.as_any().extract()?);
        self_.into_bound_py_any(py)
    }

    /// Attach or configure the delete behavior for this member.
    ///
    /// The provided behavior controls what happens when the attribute
    /// is deleted on instances (e.g. disallow deletion or remove the
    /// underlying slot value).
    pub fn del_<'py>(
        mut self_: PyRefMut<'py, Self>,
        delattr_behavior: Bound<'py, DelattrBehavior>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        {
            let mself = &mut *self_;
            if mself.delattr.is_some() {
                mself
                    .multiple_settings
                    .entry("del_".into())
                    .and_modify(|e| *e += 1)
                    .or_insert(2);
            }
            mself.delattr = Some(delattr_behavior.as_any().extract()?);
        }
        Ok(self_)
    }

    /// Set whether this member participates in pickling/deserialization.
    ///
    /// When `pickle` is true the member's value will be included in
    /// object state used by picklers; otherwise it will be omitted.
    #[pyo3(name = "pickle")]
    pub fn py_pickle<'py>(
        mut self_: PyRefMut<'py, Self>,
        pickle: bool,
    ) -> PyResult<PyRefMut<'py, Self>> {
        self_.pickle = Some(pickle);
        self_.pickle_explicit = true;
        Ok(self_)
    }

    /// Configure the forward-reference environment for this member.
    ///
    /// Accepts either a zero-argument callable that returns a mapping,
    /// a fully-qualified class/module name (string), or a sequence of
    /// such names. The environment is used when resolving forward
    /// references for type annotations.
    pub fn forward_ref_environment<'py>(
        mut self_: PyRefMut<'py, Self>,
        factory_or_modules: Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mself = &mut *self_;
        let fc = if factory_or_modules.is_callable() {
            let py = factory_or_modules.py();
            let sig = py
                .import(intern!(py, "inspect"))?
                .getattr(intern!(py, "signature"))?;
            let ob_sig_len = sig
                .call1((&factory_or_modules,))?
                .getattr(intern!(py, "parameters"))?
                .len()?;
            if ob_sig_len != 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "forward_ref_environment expect a callable taking 0 got \
                    {factory_or_modules} which takes {ob_sig_len}."
                )));
            }
            factory_or_modules.unbind()
        } else if factory_or_modules.is_exact_instance_of::<PyString>() {
            ForwardRefEnvironmentCallable {
                names: vec![factory_or_modules.clone().cast_into::<PyString>()?.unbind()],
            }
            .into_py_any(factory_or_modules.py())?
        } else if factory_or_modules.cast::<pyo3::types::PySequence>().is_ok() {
            ForwardRefEnvironmentCallable {
                names: factory_or_modules
                    .try_iter()?
                    .map(|item| Ok(item?.cast_into::<PyString>()?.unbind()))
                    .collect::<PyResult<Vec<Py<PyString>>>>()?,
            }
            .into_py_any(factory_or_modules.py())?
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "forward_ref_environment expect a callable taking 0, \
                a class fully qualified name or a sequence of fully qualified names.",
            ));
        };

        if mself.forward_ref_environment_factory.is_some() {
            mself
                .multiple_settings
                .entry("forward_ref_environment".into())
                .and_modify(|e| *e += 1)
                .or_insert(2);
        }
        mself.forward_ref_environment_factory = Some(fc);
        Ok(self_)
    }

    /// Internal state transition used by standalone behavior decorators.
    pub fn _consume_decorator<'py>(
        mut self_: PyRefMut<'py, Self>,
        method: Bound<'py, PyString>,
        behavior: Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let method_name = method.extract::<String>()?;
        let mself = &mut *self_;

        match method_name.as_str() {
            "default" => {
                let b = behavior.cast::<DefaultBehavior>()?;
                mself.consume_decorator(&method_name)?;
                mself.default = Some(b.as_any().extract()?);
            }
            "preget" => {
                let b = behavior.cast::<PreGetattrBehavior>()?;
                mself.consume_decorator(&method_name)?;
                mself.pre_getattr = Some(b.as_any().extract()?);
            }
            "postget" => {
                let b = behavior.cast::<PostGetattrBehavior>()?;
                mself.consume_decorator(&method_name)?;
                mself.post_getattr = Some(b.as_any().extract()?);
            }
            "preset" => {
                let b = behavior.cast::<PreSetattrBehavior>()?;
                mself.consume_decorator(&method_name)?;
                mself.pre_setattr = Some(b.as_any().extract()?);
            }
            "postset" => {
                let b = behavior.cast::<PostSetattrBehavior>()?;
                mself.consume_decorator(&method_name)?;
                mself.post_setattr = Some(b.as_any().extract()?);
            }
            "coerce" => {
                let b = behavior.cast::<Coercer>()?;
                mself.consume_decorator(&method_name)?;
                mself.coerce = Some(b.as_any().extract()?);
            }
            "coerce_init" => {
                let b = behavior.cast::<Coercer>()?;
                mself.consume_decorator(&method_name)?;
                mself.coerce_init = Some(b.as_any().extract()?);
            }
            "append_value_validator" => {
                let b = behavior.cast::<ValueValidator>()?;
                let validator = b.as_any().extract()?;
                mself.consume_decorator(&method_name)?;
                if let Some(validators) = &mut mself.value_validators {
                    validators.push(validator);
                } else {
                    mself.value_validators = Some(vec![validator]);
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Unknown decorator reservation method '{method_name}'."
                )));
            }
        }
        Ok(self_)
    }
}

impl MemberBuilder {
    fn reserve_decorator(&mut self, method: &str) -> PyResult<()> {
        if !self.pending_decorator_methods.insert(method.to_string()) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Member '{name}' already reserves decorator '{method}'.",
                name = self.name.clone().unwrap_or_else(|| "<unknown>".to_string()),
            )));
        }
        Ok(())
    }

    fn ensure_direct_setting_allowed(&self, method: &str) -> PyResult<()> {
        if self.pending_decorator_methods.contains(method) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Member '{name}' reserves the '{method}' decorator. \
                 Use the matching @{method} decorator instead of calling .{method} directly.",
                name = self.name.clone().unwrap_or_else(|| "<unknown>".to_string()),
            )));
        }
        Ok(())
    }

    fn consume_decorator(&mut self, method: &str) -> PyResult<()> {
        if !self.pending_decorator_methods.remove(method) {
            let mut pending = self
                .pending_decorator_methods
                .iter()
                .cloned()
                .collect::<Vec<_>>();
            pending.sort();
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Member '{name}' has no pending '{method}' decorator; \
                 pending decorators: {pending:?}.",
                name = self.name.clone().unwrap_or_else(|| "<unknown>".to_string()),
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn pending_decorator_methods(&self) -> &HashSet<String> {
        &self.pending_decorator_methods
    }

    #[inline]
    pub fn should_inherit(&self) -> bool {
        self.inherit
    }

    #[inline]
    pub fn set_inherit(&mut self, inherit: bool) {
        self.inherit = inherit;
    }

    #[inline]
    pub fn pre_getattr(&self) -> Option<&PreGetattrBehavior> {
        self.pre_getattr.as_ref()
    }

    #[inline]
    pub fn post_getattr(&self) -> Option<&PostGetattrBehavior> {
        self.post_getattr.as_ref()
    }

    #[inline]
    pub fn pre_setattr(&self) -> Option<&PreSetattrBehavior> {
        self.pre_setattr.as_ref()
    }

    #[inline]
    pub fn post_setattr(&self) -> Option<&PostSetattrBehavior> {
        self.post_setattr.as_ref()
    }

    #[inline]
    pub fn delattr(&self) -> Option<&DelattrBehavior> {
        self.delattr.as_ref()
    }

    #[inline]
    pub fn default_behavior(&self) -> Option<&DefaultBehavior> {
        self.default.as_ref()
    }

    #[inline]
    pub fn value_validators(&self) -> Option<&Vec<ValueValidator>> {
        self.value_validators.as_ref()
    }

    #[inline]
    pub fn coercer(&self) -> Option<&Coercer> {
        self.coerce.as_ref()
    }

    #[inline]
    pub fn init_coercer(&self) -> Option<&Coercer> {
        self.coerce_init.as_ref()
    }

    #[inline]
    pub fn metadata(&self) -> &Option<HashMap<String, Py<PyAny>>> {
        &self.metadata
    }

    #[inline]
    pub fn forward_ref_environment_factory(&self) -> Option<&Py<PyAny>> {
        self.forward_ref_environment_factory.as_ref()
    }

    #[inline]
    pub fn set_default(&mut self, d: DefaultBehavior) {
        self.default = Some(d);
    }

    #[inline]
    pub fn set_pre_setattr(&mut self, v: PreSetattrBehavior) {
        self.pre_setattr = Some(v);
    }

    #[inline]
    pub fn set_delattr(&mut self, v: DelattrBehavior) {
        self.delattr = Some(v);
    }

    #[inline]
    pub fn set_type_validator(&mut self, tv: TypeValidator) {
        self.type_validator = Some(tv);
    }

    #[inline]
    pub fn take_value_validators(&mut self) -> Option<Vec<ValueValidator>> {
        self.value_validators.take()
    }

    #[inline]
    pub fn set_value_validators(&mut self, v: Vec<ValueValidator>) {
        self.value_validators = Some(v);
    }

    /// Populate unset behaviors from an existing `Member` instance.
    ///
    /// This copies any behavior or validator that is not already set on
    /// the builder from the provided `member`, enabling inheritance of
    /// default behaviors during customization.
    pub fn get_inherited_behavior_from_member(&mut self, member: &Member) {
        // Copy init behavior
        self.init = Some(member.init);
        if self.pre_getattr.is_none() {
            self.pre_getattr = Some(member.pre_getattr.clone());
        }
        if self.post_getattr.is_none() {
            self.post_getattr = Some(member.post_getattr.clone());
        }
        if self.pre_setattr.is_none() {
            self.pre_setattr = Some(member.pre_setattr.clone());
        }
        if self.post_setattr.is_none() {
            self.post_setattr = Some(member.post_setattr.clone());
        }
        if self.delattr.is_none() {
            self.delattr = Some(member.delattr.clone());
        }
        if self.default.is_none() {
            self.default = Some(member.default.clone());
        }
        if self.type_validator.is_none() {
            self.type_validator = Some(member.validator.type_validator.clone());
        }
        if self.value_validators.is_none() {
            self.value_validators = Some(member.validator.value_validators.to_vec());
        }
        if self.coerce.is_none() {
            self.coerce = member.validator.coercer.clone();
        }
        if self.coerce_init.is_none() {
            self.coerce_init = member.validator.init_coercer.clone();
        }
        if self.metadata.is_none() {
            self.metadata = clone_metadata(&member.metadata);
        }
        if self.pickle.is_none() {
            self.pickle = Some(member.pickle);
            self.pickle_explicit = member.pickle_explicit;
        }
    }

    /// Finalize the builder and construct a `Member` descriptor.
    ///
    /// Validates required fields (name, slot) and normalizes validator
    /// and coercer configuration before returning the built `Member`.
    pub fn build<'py>(self, type_name: &Bound<'py, PyString>) -> PyResult<Member> {
        let Some(name) = self.name else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot build member belonging to {type_name} without an assigned name."
            )));
        };
        let Some(index) = self.slot_index else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot build member {name} of {type_name} without an assigned slot."
            )));
        };
        let Some(init) = self.init else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot build member {name} of {type_name} without a resolved init flag."
            )));
        };
        let Some(pickle) = self.pickle else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot build member {name} of {type_name} without a resolved pickle flag."
            )));
        };
        if !self.pending_decorator_methods.is_empty() {
            let mut pending = self
                .pending_decorator_methods
                .iter()
                .cloned()
                .collect::<Vec<_>>();
            pending.sort();
            let decorators = pending
                .iter()
                .map(|method| format!("@{method}"))
                .collect::<Vec<_>>();
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Member '{name}' of {type_name} reserves {pending:?} for standalone \
                 decorators, but the matching decorators were not found: {decorators:?}.",
            )));
        }
        let py = type_name.py();
        let mut warnings_warn: Option<Py<PyAny>> = None;
        let mut get_warnings_warn = || -> PyResult<Bound<'py, PyAny>> {
            if warnings_warn.is_none() {
                warnings_warn = Some(
                    py.import(intern!(py, "warnings"))?
                        .getattr(intern!(py, "warn"))?
                        .unbind(),
                );
            }
            Ok(warnings_warn
                .as_ref()
                .expect("Initialized")
                .bind(py)
                .clone())
        };
        let mut tv = self.type_validator.unwrap_or(TypeValidator::Any {});
        if !self.multiple_settings.is_empty() {
            get_warnings_warn()?.call1((pyo3::exceptions::PyUserWarning::new_err(format!(
                "The followng behaviors of member {} of {type_name} were \
                        set multiple times: {:#?}",
                name, self.multiple_settings
            )),))?;
        }

        if (self.coerce.is_some() || self.coerce_init.is_some())
            && let TypeValidator::Any {} = &tv
            && self
                .value_validators
                .as_ref()
                .is_none_or(|vv| vv.is_empty())
        {
            get_warnings_warn()?.call1((pyo3::exceptions::PyUserWarning::new_err(format!(
                "Member {} of {} specify a coercion behavior but no type nor value validation.\
             As a consequence, the coercer will never be invoked.",
                name, type_name
            )),))?;
        }

        // For union type validators, if type inferred coercion is requested at
        // the member level we set coercion on all union validators if no specific
        // was set.
        if let TypeValidator::Union { ref mut members } = tv {
            if let Some(Coercer::TypeInferred {}) = &self.coerce {
                for m in members.iter_mut() {
                    if m.coercer.is_none() {
                        m.coercer = Some(Coercer::TypeInferred {});
                    }
                }
            }
            if let Some(Coercer::TypeInferred {}) = &self.coerce_init {
                for m in members.iter_mut() {
                    if m.init_coercer.is_none() {
                        m.init_coercer = Some(Coercer::TypeInferred {});
                    }
                }
            }
        }

        Ok(Member {
            name,
            slot_index: index,
            pre_getattr: self.pre_getattr.unwrap_or(PreGetattrBehavior::NoOp {}),
            post_getattr: self.post_getattr.unwrap_or(PostGetattrBehavior::NoOp {}),
            pre_setattr: self.pre_setattr.unwrap_or(PreSetattrBehavior::NoOp {}),
            post_setattr: self.post_setattr.unwrap_or(PostSetattrBehavior::NoOp {}),
            delattr: self.delattr.unwrap_or(DelattrBehavior::Slot {}),
            default: self.default.unwrap_or(DefaultBehavior::NoDefault {}),
            validator: Validator {
                type_validator: tv,
                value_validators: self.value_validators.unwrap_or_default().into_boxed_slice(),
                coercer: self.coerce,
                init_coercer: self.coerce_init,
            },
            metadata: self.metadata,
            init,
            pickle,
            pickle_explicit: self.pickle_explicit,
        })
    }
}

impl Clone for MemberBuilder {
    fn clone(&self) -> Self {
        MemberBuilder {
            name: self.name.clone(),
            slot_index: self.slot_index,
            pre_getattr: self.pre_getattr.clone(),
            post_getattr: self.post_getattr.clone(),
            pre_setattr: self.pre_setattr.clone(),
            post_setattr: self.post_setattr.clone(),
            delattr: self.delattr.clone(),
            default: self.default.clone(),
            type_validator: self.type_validator.clone(),
            value_validators: self.value_validators.clone(),
            coerce: self.coerce.clone(),
            coerce_init: self.coerce_init.clone(),
            metadata: clone_metadata(&self.metadata),
            forward_ref_environment_factory: {
                if let Some(fr) = self.forward_ref_environment_factory.as_ref() {
                    Python::attach(|py| Some(fr.clone_ref(py)))
                } else {
                    None
                }
            },
            inherit: self.inherit,
            init: self.init,
            require_owner: self.require_owner,
            multiple_settings: self.multiple_settings.clone(),
            pending_decorator_methods: self.pending_decorator_methods.clone(),
            pickle: self.pickle,
            pickle_explicit: self.pickle_explicit,
        }
    }
}

#[pyclass(module = "ators._ators")]
pub struct MemberCustomizationTool {
    members: HashMap<String, Option<Py<MemberBuilder>>>,
}

impl MemberCustomizationTool {
    pub fn new<'py>(members: &Bound<'py, PyDict>) -> Self {
        MemberCustomizationTool {
            members: members
                .keys()
                .iter()
                .map(|o| {
                    o.extract()
                        .expect("Internally built dict is guaranteed to contain only strings")
                })
                .map(|m| (m, None))
                .collect(),
        }
    }

    pub fn get_builders<'py>(
        &mut self,
        py: Python<'py>,
    ) -> impl Iterator<Item = (String, MemberBuilder)> {
        self.members.iter_mut().filter_map(move |(k, v)| {
            v.take().map(|v| {
                (
                    k.clone(),
                    v.extract(py).expect(
                        "MemberBuilder was constructed internally so extraction cannot fail",
                    ),
                )
            })
        })
    }
}

#[pymethods]
impl MemberCustomizationTool {
    /// Access a member builder for the given member name.
    pub fn __getitem__<'py>(
        mut self_: PyRefMut<'py, Self>,
        name: &str,
    ) -> PyResult<Bound<'py, MemberBuilder>> {
        if !self_.members.contains_key(name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "No member named '{name}' to customize."
            )));
        }
        let py = self_.py();
        let entry = self_
            .members
            .get_mut(name)
            .expect("Key is known to be in map")
            .get_or_insert_with(|| Py::new(py, MemberBuilder::default()).unwrap())
            .bind(py);
        Ok(Bound::clone(entry))
    }
}
