//! PyO3 bindings for the Expression IR.
//!
//! Converts Python `jaxminlp_api.Model` objects to Rust `ModelRepr`,
//! and exposes evaluation functions for round-trip verification.

use discopt_core::exact_affine::{Context, LabelRootProof, Refusal, SharedContext};
use numpy::{PyArrayDescrMethods, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyModule, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use std::sync::{MutexGuard, OnceLock};

use discopt_core::expr::{
    BinOp, ComplementarityRepr, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode,
    IndexElem, IndexSpec, MathFunc, ModelBuilder, ModelRepr, ObjectiveSense, UnOp, VarInfo,
    VarType,
};

// ─────────────────────────────────────────────────────────────
// PyModelRepr — opaque wrapper around ModelRepr
// ─────────────────────────────────────────────────────────────

/// One `.nl` suffix segment as handed to Python: `(kind, name, [(index, value), ...])`.
type NlSuffixEntry = (i32, String, Vec<(usize, f64)>);

#[pyclass]
pub struct PyModelRepr {
    inner: ModelRepr,
    /// The same operation owner is retained by canonical and presolve views.
    exact: OnceLock<Result<SharedContext, Refusal>>,
    canonical: OnceLock<Result<(ModelRepr, Vec<ExprId>), Refusal>>,
    is_canonical: bool,
    source_pins: Vec<Py<PyAny>>,
    source_stamp: Option<Vec<u8>>,
    source_nodes: Vec<(usize, usize)>,
    source_capture_capacities: Option<[usize; 21]>,
    label_owner: OnceLock<std::sync::Mutex<Option<LabelOwner>>>,
    label_final_cost: OnceLock<LabelAttemptCost>,
    /// Complementarity relations recovered from a `.nl` file (empty for models
    /// built any other way). Their `body` ids reference `inner.arena` (#658).
    complementarities: Vec<ComplementarityRepr>,
    /// How many LEADING entries of `inner.constraints` came from the Rust model
    /// builder. `model_to_repr` clones the builder's constraints first and
    /// appends the expression rows after, so builder rows lead the arena while
    /// every Python writer emits them last; `write_nl` needs the boundary to put
    /// the rows back in the writers' order. Zero everywhere else, which makes
    /// that reordering the identity — the right default for a repr that came
    /// from a `.nl` parse or from a pass that rebuilt the constraint list.
    n_builder_constraints: usize,
    /// `(column, value)` starting-point entries from a `.nl` file's `x` segment
    /// (empty for models built any other way, and for every model a transform
    /// below produces). Indexed **by column**, which is why it sits out here
    /// rather than in `ModelRepr`: every presolve transform may remove, fix or
    /// renumber columns, so a transform's output must start from empty instead
    /// of inheriting indices that no longer mean anything (#1225).
    initial_point: Vec<(usize, f64)>,
    /// `.nl` suffix segments `(kind, name, [(index, value), ...])`, verbatim and in
    /// file order (#1921). Indexed by the file's numbering, so — like
    /// `initial_point` — empty for every repr a transform produces.
    suffixes: Vec<NlSuffixEntry>,
}

/// A native complete root proof. No Python constructor or mutable authority.
#[pyclass(frozen)]
pub struct PyLabelRootProof {
    proof: LabelRootProof,
    representation: Py<PyModelRepr>,
}

impl PyLabelRootProof {
    fn representation<'py>(
        &self,
        py: Python<'py>,
        raw: &Bound<'py, PyAny>,
    ) -> PyResult<PyRef<'py, PyModelRepr>> {
        let original = self.representation.bind(py);
        if !raw.is_exact_instance_of::<PyModelRepr>() || !raw.is(original) {
            original.borrow().refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        raw.extract()
    }
}

#[pymethods]
impl PyLabelRootProof {
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError>{
        visit.call(&self.representation)
    }

    fn export(&self, py: Python<'_>, rep: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let rep = self.representation(py, rep)?;
        let value = {
            let mut context = rep.exact_guard()?;
            // CPython float/list/tuple payload and wrapper envelopes, additional
            // to the exact native vector clone reserved by proof.export.
            let n = context.source().n_vars;
            context
                .charge_capture(
                    n + 1,
                    0,
                    n.checked_mul(64)
                        .and_then(|n| n.checked_add(512))
                        .ok_or_else(|| exact_error(Refusal::Budget))?,
                )
                .map_err(exact_error)?;
            self.proof.export(&mut context).map_err(exact_error)?
        };
        rep.export_value(py, value)
    }

    fn validate(
        &self,
        py: Python<'_>,
        rep: &Bound<'_, PyAny>,
        point: &Bound<'_, PyAny>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let rep = self.representation(py, rep)?;
        if !objective.is_exact_instance_of::<pyo3::types::PyFloat>() {
            rep.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let value: f64 = objective.extract()?;
        let width = rep.inner.n_vars;
        // Existing strict scalar/copy boundary excludes conversion hooks.
        let point = match rep.read_proof_vector(point, width, true) {
            Ok(point) => point,
            Err(error) => {
                let mut context = rep.exact_guard()?;
                if let Err(reason) = context.poll() {
                    context.refuse(reason);
                }
                return Err(error);
            }
        };
        self.proof
            .validate(&mut *rep.exact_guard()?, &point, value)
            .map_err(exact_error)?;
        drop(rep.attached_guard()?);
        Ok(true)
    }
}

// CPython context APIs are present in the pinned interpreter but excluded
// from pyo3-ffi's abi3 namespace. Keep the pinned C signatures local.
unsafe extern "C" {
    #[link_name = "PyContextVar_Type"]
    static mut LABEL_CONTEXTVAR_TYPE: pyo3::ffi::PyTypeObject;
    #[link_name = "PyContextVar_Get"]
    fn label_ffi_context_get(var:*mut pyo3::ffi::PyObject, default:*mut pyo3::ffi::PyObject,
        value:*mut *mut pyo3::ffi::PyObject)->std::os::raw::c_int;
    #[link_name = "PyContextVar_Set"]
    fn label_ffi_context_set(var:*mut pyo3::ffi::PyObject,value:*mut pyo3::ffi::PyObject)->*mut pyo3::ffi::PyObject;
    #[link_name = "PyContextVar_Reset"]
    fn label_ffi_context_reset(var:*mut pyo3::ffi::PyObject,token:*mut pyo3::ffi::PyObject)->std::os::raw::c_int;
}

// One protected Model slot and one protected Operation slot, not a registry.
struct LabelSlotBinding {
    model_class: Py<PyAny>, model_member: Py<PyAny>,
    operation_class: Py<PyAny>, operation_member: Py<PyAny>, namespace:Py<PyDict>,
}
static LABEL_SLOTS: OnceLock<LabelSlotBinding> = OnceLock::new();
#[pyclass(frozen)]
struct LabelReadOnlySlot;
#[pymethods]
impl LabelReadOnlySlot {
    fn __get__(&self,_instance:&Bound<'_,PyAny>,_owner:Option<&Bound<'_,PyAny>>)->PyResult<()> {
        Err(pyo3::exceptions::PyAttributeError::new_err("private operation association"))
    }
    fn __set__(&self,_instance:&Bound<'_,PyAny>,_value:&Bound<'_,PyAny>)->PyResult<()> {
        Err(pyo3::exceptions::PyAttributeError::new_err("read-only operation association"))
    }
    fn __delete__(&self,_instance:&Bound<'_,PyAny>)->PyResult<()> {
        Err(pyo3::exceptions::PyAttributeError::new_err("read-only operation association"))
    }
}
// Heap-type __slots__ descriptors refer to mutable PyMemberDef records.
// Seal that record too, so a descriptor saved before facade installation cannot
// assign through __set__. Native access uses its validated absolute offset.
#[repr(C)]
struct LabelMemberDef{name:*const std::os::raw::c_char,kind:std::os::raw::c_int,offset:isize,
    flags:std::os::raw::c_int,doc:*const std::os::raw::c_char}
#[repr(C)]
struct LabelMemberDescriptor{object:pyo3::ffi::PyObject,class:*mut pyo3::ffi::PyObject,
    name:*mut pyo3::ffi::PyObject,qualname:*mut pyo3::ffi::PyObject,member:*mut LabelMemberDef}
fn seal_label_member(class:&Bound<'_,PyAny>,descriptor:&Bound<'_,PyAny>)->PyResult<()>{
    unsafe{
        if std::mem::size_of::<pyo3::ffi::PyObject>()!=16
            || std::mem::size_of::<LabelMemberDescriptor>()!=48
            || std::mem::size_of::<LabelMemberDef>()!=40
            || !std::ffi::CStr::from_ptr(pyo3::ffi::Py_GetVersion()).to_bytes().starts_with(b"3.13."){
            return Err(exact_error(Refusal::Source));
        }
        let d=&*(descriptor.as_ptr() as *const LabelMemberDescriptor);
        if d.class!=class.as_ptr() || d.member.is_null(){return Err(exact_error(Refusal::Source));}
        let m=&mut *d.member;
        let size=class.getattr("__basicsize__")?.extract::<usize>()?;
        if m.kind!=16 || m.flags & 8 !=0 || m.offset<16
            || m.offset as usize+8>size || m.offset as usize%8!=0{
            return Err(exact_error(Refusal::Source));
        }
        m.flags|=1; // Py_READONLY; also affects previously retained descriptors.
    }Ok(())
}
fn label_slot_read<'py>(py:Python<'py>,object:&Bound<'py,PyAny>,model:bool)->PyResult<Bound<'py,PyAny>>{
    let s=LABEL_SLOTS.get().ok_or_else(||exact_error(Refusal::Source))?;
    let (class,member)=if model{(&s.model_class,&s.model_member)}else{(&s.operation_class,&s.operation_member)};
    if !object.get_type().is(class.bind(py)){return Err(exact_error(Refusal::Source));}
    let d=unsafe{&*(member.as_ptr() as *const LabelMemberDescriptor)};
    let value=unsafe{*(object.as_ptr().cast::<u8>().offset((*d.member).offset).cast::<*mut pyo3::ffi::PyObject>())};
    if value.is_null(){Ok(py.None().into_bound(py))}
    else{Ok(unsafe{Bound::<PyAny>::from_borrowed_ptr(py,value)})}
}
fn label_slot_write(py:Python<'_>,object:&Bound<'_,PyAny>,model:bool,value:&Bound<'_,PyAny>)->PyResult<()>{
    let s=LABEL_SLOTS.get().ok_or_else(||exact_error(Refusal::Source))?;
    let (class,member)=if model{(&s.model_class,&s.model_member)}else{(&s.operation_class,&s.operation_member)};
    if !object.get_type().is(class.bind(py)){return Err(exact_error(Refusal::Source));}
    unsafe{
        let d=&*(member.as_ptr() as *const LabelMemberDescriptor);
        let slot=object.as_ptr().cast::<u8>().offset((*d.member).offset).cast::<*mut pyo3::ffi::PyObject>();
        let old=*slot;
        pyo3::ffi::Py_INCREF(value.as_ptr());
        *slot=value.as_ptr();
        // Caller retains the prior representation/scope through this mutation.
        pyo3::ffi::Py_XDECREF(old);
    }Ok(())
}
fn label_callback<'py>(py:Python<'py>,name:&str)->PyResult<Bound<'py,PyAny>>{
    let fields=LABEL_SLOTS.get().ok_or_else(||exact_error(Refusal::Source))?.namespace.bind(py);
    if !bounded_label_dictionary(fields,128)
        || fields.iter().any(|(k,_)|!k.is_exact_instance_of::<PyString>()){
        return Err(exact_error(Refusal::Source));
    }
    fields.get_item(name)?.ok_or_else(||exact_error(Refusal::Source))
}
fn label_context_get<'py>(py:Python<'py>,variable:&Bound<'py,PyAny>)->PyResult<Bound<'py,PyAny>>{
    let mut value=std::ptr::null_mut();
    if unsafe{label_ffi_context_get(variable.as_ptr(),std::ptr::null_mut(),&mut value)}!=0{
        return Err(PyErr::fetch(py));
    }
    if value.is_null(){Ok(py.None().into_bound(py))}else{Ok(unsafe{Bound::<PyAny>::from_owned_ptr(py,value)})}
}
fn label_context_reset(py:Python<'_>,variable:&Bound<'_,PyAny>,token:&Bound<'_,PyAny>)->PyResult<()>{
    if unsafe{label_ffi_context_reset(variable.as_ptr(),token.as_ptr())}!=0{return Err(PyErr::fetch(py));}
    Ok(())
}

#[derive(Default,Clone,Copy)]
struct LabelAttemptCost {requested:u64,admitted:u64,overflow:bool}
impl LabelAttemptCost {
    fn request(&mut self){match self.requested.checked_add(1){Some(v)=>self.requested=v,None=>self.overflow=true}}
    fn admit(&mut self){match self.admitted.checked_add(1){Some(v)=>self.admitted=v,None=>self.overflow=true}}
}
#[derive(Clone,Copy)]
struct LabelCell {id:usize,scope:bool}
const LABEL_CELL_BASE_OPS:usize=100_000;
const LABEL_CELL_RESULT_OPS:usize=10_000;
const LABEL_CELL_BASE_ENTRIES:usize=368;
const LABEL_CELL_RESULT_ENTRIES:usize=52;
fn label_cell_slots(n:usize)->PyResult<usize>{
    n.checked_mul(4).and_then(|n|n.checked_add(48)).ok_or_else(||exact_error(Refusal::Budget))
}
// Snapshots share both storage and cursor. No Python inspection field owns
// capacity. Slots are visited by the containing representation's GC traversal.
struct LabelArena { slots: Vec<Option<PyObject>>, used: usize }
type SharedLabelArena = std::sync::Arc<std::sync::Mutex<LabelArena>>;
fn label_retire(_py:Python<'_>,owner:&mut LabelOwner,value:&Bound<'_,PyAny>)->PyResult<()>{
    let mut arena=owner.retired.lock().map_err(|_|exact_error(Refusal::Source))?;
    let i=arena.used;
    if i>=arena.slots.len(){return Err(exact_error(Refusal::Budget));}
    arena.slots[i]=Some(value.clone().unbind()); arena.used=i+1; Ok(())
}
fn label_grow_retirement(_py:Python<'_>,owner:&mut LabelOwner,extra:usize)->PyResult<()>{
    let mut arena=owner.retired.lock().map_err(|_|exact_error(Refusal::Source))?;
    let old=arena.slots.len();
    let capacity=old.checked_add(extra).ok_or_else(||exact_error(Refusal::Budget))?;
    owner.context.lock().map_err(|_|exact_error(Refusal::Source))?
        .reserve_label_publication(4*(old+capacity)+64,old+capacity,
            (old+capacity)*std::mem::size_of::<Option<PyObject>>()+128).map_err(exact_error)?;
    let mut slots=Vec::with_capacity(capacity); slots.resize_with(capacity,||None);
    for (target,source) in slots.iter_mut().zip(arena.slots.iter_mut()){*target=source.take();}
    arena.slots=slots; Ok(())
}
// This marker is native, nonweak and covers every decref in a release, including
// scope/representation default drops. Never keep an owner/arena lock over it.
std::thread_local!{static LABEL_RELEASING:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
struct LabelReleaseGuard;
impl LabelReleaseGuard {
    fn new()->Self{LABEL_RELEASING.with(|v|v.set(v.get()+1));Self}
    fn check()->PyResult<()>{
        if LABEL_RELEASING.with(|v|v.get()!=0){Err(exact_error(Refusal::Source))}else{Ok(())}
    }
}
impl Drop for LabelReleaseGuard{fn drop(&mut self){LABEL_RELEASING.with(|v|v.set(v.get()-1));}}
// Release a completed association before a new operation is admitted. All old
// guards are destroyed inside the native marker, even if a weak scope is dead.
fn label_release_completed(py:Python<'_>,model:&Bound<'_,PyAny>)->PyResult<()>{
    LabelReleaseGuard::check()?;
    let _release=LabelReleaseGuard::new();
    let association=label_slot_read(py,model,true)?;
    if let Ok(rep)=association.extract::<PyRef<'_,PyModelRepr>>(){
        let old=if let Some(lock)=rep.label_owner.get(){
            let mut guard=lock.lock().map_err(|_|exact_error(Refusal::Source))?;
            if guard.as_ref().is_some_and(|o|o.completed){guard.take()}else{None}
        }else{None};
        if let Some(old)=old{
            label_slot_write(py,model,true,&py.None().into_bound(py))?;
            label_slot_write(py,old.operation.bind(py),false,&py.None().into_bound(py))?;
            // Retire closed scopes with the association. Their fields may own
            // destructor-sensitive manager return values.
            let slots=std::mem::take(&mut old.retired.lock().map_err(|_|exact_error(Refusal::Source))?.slots);
            for value in slots.into_iter().flatten(){
                if let Ok(scope)=value.bind(py).downcast::<LabelScope>(){scope.borrow_mut().clear_refs(py);}
                drop(value);
            }
            drop(old);
        }
    }
    Ok(())
}
impl LabelOwner{
    fn admit(&mut self,py:Python<'_>,scope:bool)->PyResult<usize>{
        if self.native_thread!=std::thread::current().id()
            || (scope && (self.terminating || self.cells.last().is_some_and(|c|!c.scope))){
            self.context.lock().map_err(|_|exact_error(Refusal::Source))?.refuse(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let n=self.owned.bind(py).len();
        let entries=n.checked_mul(LABEL_CELL_RESULT_ENTRIES).and_then(|n|n.checked_add(LABEL_CELL_BASE_ENTRIES))
            .ok_or_else(||exact_error(Refusal::Budget))?;
        let ops=n.checked_mul(LABEL_CELL_RESULT_OPS).and_then(|n|n.checked_add(LABEL_CELL_BASE_OPS))
            .ok_or_else(||exact_error(Refusal::Budget))?;
        {
            let mut c=self.context.lock().map_err(|_|exact_error(Refusal::Source))?;
            c.poll().map_err(exact_error)?;
            c.reserve_label_publication(ops,entries,entries*128+4096).map_err(exact_error)?;
            c.reserve_label_publication(self.cells.len()+32,self.cells.len()+1,
                (self.cells.len()+1)*std::mem::size_of::<LabelCell>()+2048).map_err(exact_error)?;
        }
        label_grow_retirement(py,self,label_cell_slots(n)?)?;
        let id=self.next_cell.checked_add(1).ok_or_else(||exact_error(Refusal::Budget))?;
        let mut cells=Vec::with_capacity(self.cells.len()+1);
        cells.extend_from_slice(&self.cells);cells.push(LabelCell{id,scope});
        self.cells=cells;self.next_cell=id;
        if scope{self.depth+=1;self.attempts.admit();}
        Ok(id)
    }
    fn consume(&mut self,id:usize)->PyResult<()>{
        if self.cells.last().map(|c|c.id)!=Some(id){return Err(exact_error(Refusal::Source));}
        let cell=self.cells.pop().unwrap();if cell.scope{self.depth-=1;}Ok(())
    }
    fn extend_stage(&mut self,py:Python<'_>)->PyResult<()>{
        if self.depth==0 || self.terminating || self.native_thread!=std::thread::current().id(){return Err(exact_error(Refusal::Source));}
        let cells=self.cells.len();
        {
            let mut c=self.context.lock().map_err(|_|exact_error(Refusal::Source))?;
            c.poll().map_err(exact_error)?;
            c.reserve_label_publication(cells.checked_mul(LABEL_CELL_RESULT_OPS).ok_or_else(||exact_error(Refusal::Budget))?,
                cells.checked_mul(LABEL_CELL_RESULT_ENTRIES).ok_or_else(||exact_error(Refusal::Budget))?,
                cells.checked_mul(LABEL_CELL_RESULT_ENTRIES*128).ok_or_else(||exact_error(Refusal::Budget))?)
                .map_err(exact_error)?;
        }
        label_grow_retirement(py,self,cells.checked_mul(4).ok_or_else(||exact_error(Refusal::Budget))?)
    }
}
// Pinned 64-bit CPython3.13 dictionary layout. Capacity is checked before
// PyDict_Next, so sparse tables cannot conceal an unbounded scan.
#[repr(C)]
struct LabelDictHeader{object:pyo3::ffi::PyObject,used:isize,version:u64,keys:*const LabelKeysHeader,values:*const std::ffi::c_void}
#[repr(C)]
struct LabelKeysHeader{refs:isize,log_size:u8,log_indices:u8,kind:u8,pad:u8,version:u32,usable:isize,entries:isize}
fn label_dictionary_shape(dict:&Bound<'_,PyDict>,limit:usize)->PyResult<(usize,usize)>{
    unsafe{
        if !dict.is_exact_instance_of::<PyDict>() || std::mem::size_of::<pyo3::ffi::PyObject>()!=16
            || std::mem::size_of::<LabelKeysHeader>()!=32
            || !std::ffi::CStr::from_ptr(pyo3::ffi::Py_GetVersion()).to_bytes().starts_with(b"3.13."){
            return Err(exact_error(Refusal::Source));
        }
        let header=&*(dict.as_ptr() as *const LabelDictHeader);
        if header.keys.is_null(){return Err(exact_error(Refusal::Source));}
        let keys=&*header.keys;
        let slots=1usize.checked_shl(keys.log_size as u32).ok_or_else(||exact_error(Refusal::Budget))?;
        let envelope=limit.checked_mul(4).and_then(|n|n.checked_add(32))
            .and_then(usize::checked_next_power_of_two).ok_or_else(||exact_error(Refusal::Budget))?;
        if header.used<0 || keys.entries<0 || header.used as usize>limit
            || keys.entries as usize>limit || slots>envelope{
            return Err(exact_error(Refusal::Budget));
        }
        Ok((keys.entries as usize,slots))
    }
}
fn bounded_label_dictionary(dict:&Bound<'_,PyDict>,limit:usize)->bool{
    label_dictionary_shape(dict,limit).is_ok()
}
// Admission precedes iteration, string conversion and every following lookup
// span. GIL held, GC disabled, and only exact builtin strings are admitted.
fn label_admit_dictionary(rep:&PyModelRepr,dict:&Bound<'_,PyDict>,limit:usize,lookups:usize)->PyResult<()>{
    let (entries,slots)=label_dictionary_shape(dict,limit)?;
    rep.exact_guard()?.reserve_label_publication(entries+1,0,0).map_err(exact_error)?;
    let mut names=0usize;let mut longest=0usize;
    for (key,_) in dict.iter(){
        if !key.is_exact_instance_of::<PyString>(){return Err(exact_error(Refusal::Source));}
        let n=unsafe{pyo3::ffi::PyUnicode_GetLength(key.as_ptr())} as usize;
        if n>256{return Err(exact_error(Refusal::Budget));}
        names=names.checked_add(n*4).ok_or_else(||exact_error(Refusal::Budget))?;
        longest=longest.max(n);
    }
    let probes=lookups.checked_mul(slots).and_then(|n|n.checked_mul(2+longest))
        .and_then(|n|n.checked_add(names+entries)).ok_or_else(||exact_error(Refusal::Budget))?;
    rep.exact_guard()?.reserve_label_publication(probes,0,names).map_err(exact_error)
}
fn label_namespace_copy<'py>(py:Python<'py>,old:&Bound<'py,PyDict>,limit:usize)->PyResult<Bound<'py,PyDict>>{
    let fields=PyDict::new(py);
    if bounded_label_dictionary(old,512){
        for (k,v) in old.iter().take(limit){
            if k.is_exact_instance_of::<PyString>() && unsafe{pyo3::ffi::PyUnicode_GetLength(k.as_ptr())}<=128{
                fields.set_item(k,v)?;
            }
        }
    }
    Ok(fields)
}

std::thread_local!{
    static LABEL_ACTIVE_ROOT:std::cell::RefCell<Option<Py<PyAny>>>=const{std::cell::RefCell::new(None)};
}
fn label_active_root(py:Python<'_>)->PyResult<Option<Py<LabelScope>>>{
    LABEL_ACTIVE_ROOT.with(|cell|{
        let weak=cell.borrow().as_ref().map(|v|v.clone_ref(py));
        if let Some(weak)=weak{
            let value=unsafe{pyo3::ffi::PyWeakref_GetObject(weak.as_ptr())};
            if value.is_null(){return Err(PyErr::fetch(py));}
            let value=unsafe{Bound::<PyAny>::from_borrowed_ptr(py,value)};
            if !value.is_none(){return Ok(Some(value.extract()?));}
        }Ok(None)
    })
}
fn label_set_root(py:Python<'_>,scope:&Py<LabelScope>)->PyResult<()>{
    let raw=unsafe{pyo3::ffi::PyWeakref_NewRef(scope.as_ptr(),std::ptr::null_mut())};
    let weak=unsafe{Bound::<PyAny>::from_owned_ptr_or_err(py,raw)?}.unbind();
    LABEL_ACTIVE_ROOT.with(|cell|*cell.borrow_mut()=Some(weak));Ok(())
}
fn label_clear_root(){
    LABEL_ACTIVE_ROOT.with(|cell|{cell.borrow_mut().take();});
}
#[pyclass(weakref)]
struct LabelScope {
    model:Py<PyAny>,variable:Py<PyAny>,manager:Option<Py<PyAny>>,
    operation:Option<Py<PyAny>>,representation:Option<Py<PyModelRepr>>,
    teardown:Option<Py<PyAny>>,close_failure:Option<Py<PyAny>>,token:Option<Py<PyAny>>,
    limit:Option<f64>,cell:Option<usize>,entered:bool,closed:bool,
    constructor_ready:bool,capture_ready:bool,root:bool,pending:LabelAttemptCost,native_thread:std::thread::ThreadId,
}
impl LabelScope {
    fn clear_refs(&mut self,py:Python<'_>){
        let _release=LabelReleaseGuard::new();
        self.manager=None;self.operation=None;self.teardown=None;
        self.close_failure=None;self.token=None;self.representation=None;
        self.model=py.None();self.variable=py.None();
    }
}
impl Drop for LabelScope{fn drop(&mut self){Python::with_gil(|py|self.clear_refs(py));}}
impl PyModelRepr {
    fn clear_refs(&mut self,_py:Python<'_>){
        let _release=LabelReleaseGuard::new();
        let owner=self.label_owner.get().and_then(|lock|lock.lock().ok().and_then(|mut o|o.take()));
        self.source_pins.clear();drop(owner);
    }
}
impl Drop for PyModelRepr{fn drop(&mut self){Python::with_gil(|py|self.clear_refs(py));}}
#[pymethods]
impl LabelScope{
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError>{
        visit.call(&self.model)?;visit.call(&self.variable)?;
        if let Some(v)=&self.manager{visit.call(v)?;}if let Some(v)=&self.operation{visit.call(v)?;}
        if let Some(v)=&self.representation{visit.call(v)?;}if let Some(v)=&self.teardown{visit.call(v)?;}
        if let Some(v)=&self.token{visit.call(v)?;}if let Some(v)=&self.close_failure{visit.call(v)?;}Ok(())
    }
    fn __clear__(&mut self,py:Python<'_>){self.clear_refs(py);}
    #[getter]
    fn gen(&self,py:Python<'_>)->PyResult<PyObject>{
        Ok(self.manager.as_ref().ok_or_else(||exact_error(Refusal::Source))?.bind(py).getattr("gen")?.unbind())
    }
    fn __enter__(slf:Py<Self>,py:Python<'_>)->PyResult<PyObject>{
        LabelReleaseGuard::check()?;
        let _gc=CaptureGcGuard::new(py);
        let (model,variable,limit)={
            let mut s=slf.borrow_mut(py);
            if s.native_thread!=std::thread::current().id() || s.entered || s.closed{return Err(exact_error(Refusal::Source));}
            s.entered=true;(s.model.clone_ref(py),s.variable.clone_ref(py),s.limit)
        };
        if let Some(root)=label_active_root(py)?{
            let original=root.borrow(py);
            if !original.model.bind(py).is(model.bind(py)){
                if let Some(rep)=original.representation.as_ref(){rep.bind(py).borrow().refuse_exact(Refusal::Source);}
                return Err(exact_error(Refusal::Source));
            }
            if original.constructor_ready || original.capture_ready || original.representation.is_none(){
                return Err(exact_error(Refusal::Source));
            }
        }
        label_release_completed(py,model.bind(py))?;
        let association=label_slot_read(py,model.bind(py),true)?;
        if let Some(root)=label_active_root(py)?{
            if let Some(rep)=root.borrow(py).representation.as_ref(){
                if !association.is(rep.bind(py)){
                    rep.bind(py).borrow().refuse_exact(Refusal::Source);
                    return Err(exact_error(Refusal::Source));
                }
            }
        }
        let observed=label_context_get(py,variable.bind(py))?;
        if association.is_none(){
            if !observed.is_none(){return Err(exact_error(Refusal::Source));}
            {
                let mut s=slf.borrow_mut(py);s.root=true;s.constructor_ready=true;
            }
            label_set_root(py,&slf)?;
            label_slot_write(py,model.bind(py),true,slf.bind(py).as_any())?;
        }else{
            let rep=association.extract::<Py<PyModelRepr>>()?;
            let r=rep.bind(py).borrow();
            let owner=r.retained_label_owner(py)?.ok_or_else(||exact_error(Refusal::Source))?;
            if !observed.is(owner.operation.bind(py)){r.refuse_exact(Refusal::Source);return Err(exact_error(Refusal::Source));}
            // Native reservation precedes every nested generator invocation.
            r._admit_label_scope(py,slf.bind(py))?;
        }
        let entry=(||{
            let manager=label_callback(py,"_operation_body")?
                .call1((model.bind(py),limit,slf.bind(py)))?;
            slf.borrow_mut(py).manager=Some(manager.clone().unbind());
            {
                let value=manager.call_method0("__enter__")?;
                let s=slf.borrow(py);
                if s.cell.is_none() || !s.operation.as_ref().is_some_and(|v|v.bind(py).is(&value)){
                    return Err(exact_error(Refusal::Source));
                }
                Ok(value.unbind())
            }
        })();
        match entry{
            Ok(op)=>Ok(op),
            Err(error)=>{
                if slf.borrow(py).cell.is_some(){
                    let _=finish_label_scope(py,&slf,Some(&error),true);
                }else if slf.borrow(py).root{
                    if let Some(rep)=slf.borrow(py).representation.as_ref(){
                        if let Some(lock)=rep.bind(py).borrow().label_owner.get(){
                            let _=lock.lock().map(|mut owner|owner.take());
                        }
                    }
                    label_clear_root();
                    label_slot_write(py,model.bind(py),true,&py.None().into_bound(py))?;
                }
                slf.borrow_mut(py).closed=true;Err(error)
            }
        }
    }
    fn __exit__(slf:Py<Self>,py:Python<'_>,kind:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>,traceback:&Bound<'_,PyAny>)->PyResult<bool>{
        {
            let s=slf.borrow(py);
            if s.native_thread!=std::thread::current().id(){return Err(exact_error(Refusal::Source));}
            let rep=s.representation.as_ref().ok_or_else(||exact_error(Refusal::Source))?;
            let r=rep.bind(py).borrow();
            let mut lock=r.label_owner.get().ok_or_else(||exact_error(Refusal::Source))?
                .lock().map_err(|_|exact_error(Refusal::Source))?;
            let owner=lock.as_mut().ok_or_else(||exact_error(Refusal::Source))?;
            if s.closed || owner.cells.last().map(|c|c.id)!=s.cell{
                owner.attempts.request();
                return Err(exact_error(Refusal::Source));
            }
            owner.terminating=true;
        }
        let manager={
            let mut s=slf.borrow_mut(py);
            if s.closed || s.cell.is_none(){return Err(exact_error(Refusal::Source));}
            s.closed=true;s.manager.as_ref().unwrap().clone_ref(py)
        };
        let active=if value.is_none(){None}else{Some(PyErr::from_value(value.clone()))};
        let delivered=manager.bind(py).call_method1("__exit__",(kind,value,traceback));
        // Force generator teardown before the terminal barrier, even if a
        // caller replaced contextlib's exit method. Original generator has one
        // yield and no yield in teardown. All teardown errors stay retained.
        let closed=(||{manager.bind(py).getattr("gen")?.call_method0("close")?;Ok::<(),PyErr>(())})();
        {
            let mut s=slf.borrow_mut(py);
            s.teardown=Some(delivered.as_ref()
                .map_or_else(|e|e.value_bound(py).clone().unbind().into_any(),|v|v.clone().unbind()));
            s.close_failure=closed.as_ref().err().map(|e|e.value_bound(py).clone().unbind().into_any());
        }
        let generated=delivered.as_ref().err().or(closed.as_ref().err());
        let primary=active.as_ref().or(generated);
        let terminal=finish_label_scope(py,&slf,primary,false);
        if active.is_some(){return Ok(false);}
        if let Err(error)=delivered{return Err(error);}
        closed?;terminal?;Ok(false)
    }
}
fn finish_label_scope(py:Python<'_>,scope:&Py<LabelScope>,primary:Option<&PyErr>,enter_failure:bool)->PyResult<()>{
    let (rep,cell,root,model)={
        let mut s=scope.borrow_mut(py);
        (s.representation.as_ref().ok_or_else(||exact_error(Refusal::Source))?.clone_ref(py),
         s.cell.take().ok_or_else(||exact_error(Refusal::Source))?,s.root,s.model.clone_ref(py))
    };
    let _gc=CaptureGcGuard::new(py);
    let reset_error=if root{
        let s=scope.borrow(py);
        if let Some(token)=s.token.as_ref(){
            match label_context_get(py,s.variable.bind(py)){
                Ok(current) if s.operation.as_ref().is_some_and(|op|op.bind(py).is(&current))=>
                    label_context_reset(py,s.variable.bind(py),token.bind(py)).err(),
                Err(e)=>Some(e),
                _=>None,
            }
        }else{None}
    }else{None};
    let r=rep.bind(py).borrow();
    {
        let mut lock=r.label_owner.get().ok_or_else(||exact_error(Refusal::Source))?
            .lock().map_err(|_|exact_error(Refusal::Source))?;
        let owner=lock.as_mut().ok_or_else(||exact_error(Refusal::Source))?;
        label_retire(py,owner,scope.bind(py).as_any())?;
        if let Some(error)=reset_error.as_ref(){label_retire(py,owner,error.value_bound(py))?;}
    }
    let terminal=if primary.is_none() && reset_error.is_none(){
        let expected=r._label_expected(py)?;
        let tuple=expected.as_ref().map(|v|v.bind(py).downcast::<PyTuple>()).transpose()?;
        r.source_matches_native(py,model.bind(py),tuple,true).and_then(|matches|{
            if matches{Ok(())}else{
                let error=label_callback(py,"SourceRefusal")?.call1(("source changed during the operation",))?;
                Err(PyErr::from_value(error))
            }
        })
    }else{Ok(())};
    let selected=primary.or(reset_error.as_ref()).or(terminal.as_ref().err());
    let mut owner=r.label_owner.get().unwrap().lock().map_err(|_|exact_error(Refusal::Source))?
        .take().ok_or_else(||exact_error(Refusal::Source))?;
    let cleanup=(||{
        if let Some(error)=selected{
            r.refuse_exact(Refusal::Source);
            retain_label_failure(py,&mut owner,error.value_bound(py))?;
            withdraw_label_owner(py,&mut owner)?;
        }
        // An accepted cell remains live until actual-error retention and the
        // complete original population/cache withdrawal are finished.
        owner.consume(cell)?;
        owner.terminating=false;owner.completed=root;
        Ok(())
    })();
    if root{let _=r.label_final_cost.set(owner.attempts);label_clear_root();}
    *r.label_owner.get().unwrap().lock().map_err(|_|exact_error(Refusal::Source))?=Some(owner);
    if primary.is_some(){return Ok(());}
    if let Some(error)=reset_error{return Err(error);}
    terminal?;cleanup?;
    if enter_failure{return Err(exact_error(Refusal::Source));}
    Ok(())
}

static LABEL_VARIABLE: OnceLock<Py<PyAny>>=OnceLock::new();

// Native retention spans staging, dispatcher telemetry and every owning scope.
// It is association storage, not proof authority; only the opaque proof validates.
struct LabelOwner {
    operation: Py<PyAny>,
    fields: Py<PyDict>,
    staged: Py<PyList>,
    owned: Py<PyTuple>,
    model: Py<PyAny>,
    context: SharedContext,
    retired: SharedLabelArena,
    completed: bool,
    cells: Vec<LabelCell>,
    next_cell: usize,
    depth: usize,
    attempts: LabelAttemptCost,
    terminating: bool,
    native_thread: std::thread::ThreadId,
}
impl LabelOwner {
    fn clone_refs(&self, py: Python<'_>) -> Self {
        Self {
            operation: self.operation.clone_ref(py), fields: self.fields.clone_ref(py),
            staged: self.staged.clone_ref(py), owned: self.owned.clone_ref(py),
            model: self.model.clone_ref(py), context:self.context.clone(),
            retired:self.retired.clone(),completed:self.completed,
            cells:Vec::new(),next_cell:self.next_cell,depth:self.depth,
            attempts:self.attempts,terminating:self.terminating,native_thread:self.native_thread,
        }
    }
}
// Failure storage is reserved at owner creation. This path uses only raw
// dictionaries and builtin values: no exception formatting, method dispatch,
// clock, user equality/hash, or decref of discarded namespace contents.
fn withdraw_label_owner(py: Python<'_>, owner: &mut LabelOwner) -> PyResult<()> {
    // The native anchor may be the last reference to a detached operation
    // namespace or stage list. Move those references onto the original Python
    // operation before the last withdrawal; release must not finalize them.
    let operation_anchor=owner.operation.clone_ref(py);
    let operation = operation_anchor.bind(py);
    let current = unsafe { Bound::<PyAny>::from_owned_ptr_or_err(py,
        pyo3::ffi::PyObject_GenericGetDict(operation.as_ptr(), std::ptr::null_mut()))? };
    let current = current.downcast::<PyDict>()?;
    label_retire(py,owner,current.as_any())?;
    let operation_fields = label_namespace_copy(py,current,64)?;
    label_retire(py,owner,operation_fields.as_any())?;
    operation_fields.set_item("_exact_label_retirement",py.None())?;
    operation_fields.set_item("_exact_label_discarded_namespace", owner.fields.bind(py))?;
    operation_fields.set_item("_exact_label_discarded_current_namespace", current)?;
    operation_fields.set_item("_exact_label_discarded_staged", owner.staged.bind(py))?;
    operation_fields.set_item("_exact_label_discarded_owned", owner.owned.bind(py))?;
    operation_fields.set_item("_failure", "exact_label operation failed")?;
    if unsafe { pyo3::ffi::PyObject_GenericSetDict(operation.as_ptr(), operation_fields.as_ptr(), std::ptr::null_mut()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    let population=owner.owned.clone_ref(py);
    for entry in population.bind(py).iter() {
        let entry = entry.downcast::<PyTuple>()?;
        let result = entry.get_item(0)?;
        let old = unsafe { Bound::<PyAny>::from_owned_ptr_or_err(py,
            pyo3::ffi::PyObject_GenericGetDict(result.as_ptr(), std::ptr::null_mut()))? };
        label_retire(py,owner,&old)?;
        let fields = PyDict::new(py);
        label_retire(py,owner,fields.as_any())?;
        for key in ["x", "objective", "bound", "root_bound", "root_gap", "root_time",
            "gap", "wall_time", "bound_source", "termination", "constraint_duals",
            "bound_duals_lower", "bound_duals_upper", "kkt", "solve_report",
            "pounce_qp_iterate", "infeasibility_certificate", "last_iterate",
            "last_iterate_violation", "mip_nlp_trace", "validation_report"] {
            fields.set_item(key, py.None())?;
        }
        for key in ["bound_valid", "gap_certified", "convex_fast_path", "nlp_bb"] {
            fields.set_item(key, false)?;
        }
        fields.set_item("status", "error")?;
        fields.set_item("algorithm_route", "source-bound:exact-label-withdrawn")?;
        fields.set_item("error", "exact_label operation failed")?;
        fields.set_item("node_count", 0)?;
        fields.set_item("mip_count", 0)?;
        fields.set_item("_model", owner.model.bind(py))?;
        let stats = PyDict::new(py);
        stats.set_item("source_refusal", "exact_label operation failed")?;
        for key in ["global_bound_qualified", "source_point_checked"] { stats.set_item(key, false)?; }
        for key in ["certificate_scope", "primal_scope"] { stats.set_item(key, py.None())?; }
        fields.set_item("solver_stats", stats)?;
        fields.set_item("_exact_label_discarded_namespace", old)?;
        if unsafe { pyo3::ffi::PyObject_GenericSetDict(result.as_ptr(), fields.as_ptr(), std::ptr::null_mut()) } != 0 {
            return Err(PyErr::fetch(py));
        }
    }
    // Preserve all bounded exact model fields, retaining its original namespace
    // so removing the old cache cannot invoke a finalizer during cleanup.
    let model_anchor=owner.model.clone_ref(py);
    let model = model_anchor.bind(py);
    let old = unsafe { Bound::<PyAny>::from_owned_ptr_or_err(py,
        pyo3::ffi::PyObject_GenericGetDict(model.as_ptr(), std::ptr::null_mut()))? };
    let old = old.downcast::<PyDict>()?;
    label_retire(py,owner,old.as_any())?;
    let fields=label_namespace_copy(py,old,160)?;
    label_retire(py,owner,fields.as_any())?;
    fields.set_item("_last_solve_result", py.None())?;
    fields.set_item("_exact_label_discarded_namespace", old)?;
    if unsafe { pyo3::ffi::PyObject_GenericSetDict(model.as_ptr(), fields.as_ptr(), std::ptr::null_mut()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    // Owner fields were captured before hooks. Set only after checking keys;
    // the native sticky refusal is authoritative if that namespace was damaged.
    let fields = owner.fields.bind(py);
    if bounded_label_dictionary(fields,64) && fields.len() <= 64 && fields.iter().all(|(k,_)| k.is_exact_instance_of::<PyString>()) {
        if fields.get_item("_failure")?.is_some_and(|v| v.is_none() || v.is_exact_instance_of::<PyString>()) {
            fields.set_item("_failure", "exact_label operation failed")?;
        }
    }
    Ok(())
}
// contextlib can clear the exhausted operation generator before delivering
// the original exception. Keep the original Python operation on that same
// exception too, so discarded namespace finalizers cannot run in that gap.
// This is failure lifetime storage, never proof authority or a native cycle.
fn retain_label_failure(py: Python<'_>, owner: &mut LabelOwner, reason: &Bound<'_, PyAny>) -> PyResult<()> {
    label_retire(py,owner,reason)?;
    if unsafe { pyo3::ffi::PyExceptionInstance_Check(reason.as_ptr()) } == 0 {
        return Err(exact_error(Refusal::Source));
    }
    let old = unsafe { Bound::<PyAny>::from_owned_ptr_or_err(py,
        pyo3::ffi::PyObject_GenericGetDict(reason.as_ptr(), std::ptr::null_mut()))? };
    let old = old.downcast::<PyDict>()?;
    label_retire(py,owner,old.as_any())?;
    let fields=label_namespace_copy(py,old,64)?;
    label_retire(py,owner,fields.as_any())?;
    fields.set_item("_exact_label_retirement",py.None())?;
    fields.set_item("_exact_label_discarded_exception_namespace", old)?;
    fields.set_item("_exact_label_operation", owner.operation.bind(py))?;
    if unsafe { pyo3::ffi::PyObject_GenericSetDict(reason.as_ptr(), fields.as_ptr(), std::ptr::null_mut()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(())
}
fn label_tuple_complete(rep:&PyModelRepr,d:&Bound<'_,PyDict>)->PyResult<bool>{
    label_admit_dictionary(rep,d,160,40)?;
    let get=|name:&str|d.get_item(name)?.ok_or_else(||exact_error(Refusal::Source));
    let text=|name:&str,want:&str|->PyResult<bool>{let v=get(name)?;
        Ok(v.is_exact_instance_of::<PyString>() && v.extract::<&str>()?==want)};
    let number=|name:&str|->PyResult<Option<f64>>{let v=get(name)?;
        if !v.is_exact_instance_of::<pyo3::types::PyFloat>(){return Ok(None);}
        let n=v.extract::<f64>()?;Ok(n.is_finite().then_some(n))};
    let flag=|name:&str,want:bool|->PyResult<bool>{let v=get(name)?;
        Ok(v.is_exact_instance_of::<pyo3::types::PyBool>() && v.extract::<bool>()?==want)};
    let Some(value)=number("objective")? else{return Ok(false);};
    for name in ["bound","root_bound"]{if number(name)?!=Some(value){return Ok(false);}}
    for name in ["gap","root_gap"]{if number(name)?!=Some(0.0){return Ok(false);}}
    let (Some(root),Some(wall))=(number("root_time")?,number("wall_time")?)else{return Ok(false);};
    if root<0.0 || wall<root{return Ok(false);}
    for (name,want) in [("status","optimal"),("bound_source","exact_label"),("termination","gap"),
        ("algorithm_route","source-bound:exact-label-root")]{if !text(name,want)?{return Ok(false);}}
    for (name,want) in [("bound_valid",true),("gap_certified",true),("convex_fast_path",false),("nlp_bb",false)]{
        if !flag(name,want)?{return Ok(false);}
    }
    for name in ["node_count","mip_count"]{let v=get(name)?;
        if !v.is_exact_instance_of::<pyo3::types::PyInt>() || v.extract::<i64>()?!=0{return Ok(false);}}
    for name in ["constraint_duals","bound_duals_lower","bound_duals_upper","kkt","solve_report",
        "pounce_qp_iterate","infeasibility_certificate","error"]{if !get(name)?.is_none(){return Ok(false);}}
    let raw=get("solver_stats")?;
    let Ok(stats)=raw.downcast::<PyDict>()else{return Ok(false);};
    label_admit_dictionary(rep,stats,64,5)?;
    for name in ["certificate_scope","primal_scope"]{
        let Some(v)=stats.get_item(name)? else{return Ok(false);};
        if !v.is_exact_instance_of::<PyString>() || v.extract::<&str>()?!="captured-original-domain"{return Ok(false);}
    }
    for name in ["source_point_checked","global_bound_qualified"]{
        if !stats.get_item(name)?.is_some_and(|v|v.is(&true.into_pyobject(d.py()).unwrap())){return Ok(false);}
    }
    Ok(true)
}
// Prepared label-only publication. All Python calls, dict validation, point
// copies and possible old-value destruction precede the final capture. The
// successful commit replaces only exact float/None references in existing keys.
struct LabelPublication<'py> {
    results: Vec<Bound<'py, PyDict>>,
    elapsed: Vec<f64>,
    cache: Option<Bound<'py, PyDict>>,
    last: Option<Bound<'py, PyAny>>,
    entered: std::time::Instant,
    operation: Option<Bound<'py, PyAny>>,
    fields: Option<Bound<'py, PyDict>>,
    variable: Option<Bound<'py, PyAny>>,
    staged: Option<Bound<'py, PyList>>,
    owned: Option<Bound<'py, PyTuple>>,
    entries: Vec<Bound<'py, PyTuple>>,
    terminal: bool,
}
// Get the real ContextVar through raw module dictionaries. ContextVar cannot
// be subclassed; its builtin get invokes no Python owner-lookup hook.
fn fields_placeholder_rep<'py>(operation:&Bound<'py,PyAny>)->PyResult<Bound<'py,PyAny>>{
    raw_dictionary(operation)?.get_item("repr")?.ok_or_else(||exact_error(Refusal::Source))
}
fn label_operation<'py>(py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let variable=label_callback(py,"_ACTIVE")?;
    let original=LABEL_VARIABLE.get().ok_or_else(||exact_error(Refusal::Source))?;
    if !variable.is(original.bind(py)){return Err(exact_error(Refusal::Source));}
    let operation=label_context_get(py,original.bind(py))?;
    Ok((variable, operation))
}
fn raw_dictionary<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let raw = unsafe {
        Bound::<PyAny>::from_owned_ptr_or_err(
            value.py(),
            pyo3::ffi::PyObject_GenericGetDict(value.as_ptr(), std::ptr::null_mut()),
        )?
    };
    let dict = raw.downcast_into::<PyDict>()?;
    if !bounded_label_dictionary(&dict,160) || dict
        .iter()
        .any(|(k, _)| !k.is_exact_instance_of::<PyString>())
    {
        return Err(exact_error(Refusal::Source));
    }
    Ok(dict)
}
// Pinned CPython 3.13: materialization reuses cached keys and requests
// at most a 64-byte dict plus (31*8 + 32) values/order bytes.
// 384 covers their 344-byte cumulative requested payload.
// Validate the bounded current namespace before any string-key lookup.
fn label_dictionary<'py>(
    rep: &PyModelRepr, value: &Bound<'py, PyAny>, limit: usize,
) -> PyResult<Bound<'py, PyDict>> {
    rep.exact_guard()?.reserve_label_publication(limit + 30, 1, 384)
        .map_err(exact_error)?;
    let raw = unsafe {
        Bound::<PyAny>::from_owned_ptr_or_err(
            value.py(), pyo3::ffi::PyObject_GenericGetDict(value.as_ptr(), std::ptr::null_mut()),
        )?
    };
    let dict = raw.downcast_into::<PyDict>()?;
    label_admit_dictionary(rep,&dict,limit,1)?;
    Ok(dict)
}
impl<'py> LabelPublication<'py> {
    fn capture(py: Python<'py>, rep: &PyModelRepr, entered: std::time::Instant,
        expected: Option<&Bound<'py, PyTuple>>, terminal:bool,
    ) -> PyResult<Self> {
        let mut out = Self {
            results: Vec::new(),
            elapsed: Vec::new(),
            cache: None,
            last: None,
            entered,
            operation: None,
            fields: None,
            variable: None,
            staged: None,
            owned: None,
            entries: Vec::new(),terminal,
        };
        let (variable, observed) = label_operation(py)?;
        let (operation, fields, staged, owned) = if let Some(expected) = expected {
            if !expected.is_exact_instance_of::<PyTuple>() || expected.len() != 4 {
                return Err(exact_error(Refusal::Source));
            }
            let operation = expected.get_item(0)?;
            let fields = expected.get_item(1)?.downcast_into::<PyDict>()?;
            let staged = expected.get_item(2)?.downcast_into::<PyList>()?;
            let owned = expected.get_item(3)?.downcast_into::<PyTuple>()?;
            if (!terminal && !observed.is(&operation))
                || !label_dictionary(rep, &operation, 64)?.is(&fields)
                || owned.is_empty()
            {
                return Err(exact_error(Refusal::Source));
            }
            (operation, fields, staged, owned)
        } else {
            if observed.is_none() {
                return Ok(out);
            }
            let fields = label_dictionary(rep, &observed, 64)?;
            let staged = fields.get_item("_label_results")?
                .ok_or_else(|| exact_error(Refusal::Source))?.downcast_into::<PyList>()?;
            let owned = fields.get_item("_label_owned_results")?
                .ok_or_else(|| exact_error(Refusal::Source))?.downcast_into::<PyTuple>()?;
            // Staged label publication must carry the pre-callback population.
            if !owned.is_empty() || !staged.is_empty() {
                return Err(exact_error(Refusal::Source));
            }
            (observed, fields, staged, owned)
        };
        let count = owned.len();
        rep.exact_guard()?
            .reserve_label_publication(
                count
                    .checked_mul(160 * 160 + 64 * 64 + 512)
                    .ok_or_else(|| exact_error(Refusal::Budget))?,
                count
                    .checked_mul(457)
                    .ok_or_else(|| exact_error(Refusal::Budget))?,
                count
                    .checked_mul(
                        (160 + 64) * std::mem::size_of::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
                            + 256
                            + 64
                            + (164 + 64) * 128,
                    )
                    .ok_or_else(|| exact_error(Refusal::Budget))?,
            )
            .map_err(exact_error)?;
        out.entries = Vec::with_capacity(count);
        for raw in owned.iter() {
            if !raw.is_exact_instance_of::<PyTuple>() {
                return Err(exact_error(Refusal::Source));
            }
            out.entries.push(raw.downcast_into::<PyTuple>()?);
        }
        out.operation = Some(operation);
        out.fields = Some(fields);
        out.variable = Some(variable);
        out.staged = Some(staged);
        out.owned = Some(owned);
        Ok(out)
    }
    fn stage_matches(&self, rep: &PyModelRepr, model: &Bound<'py, PyAny>) -> PyResult<()> {
        let Some(fields) = &self.fields else {
            return Ok(());
        };
        // The owning object must still expose the namespace we retained.
        if !label_dictionary(rep, self.operation.as_ref().unwrap(), 64)?.is(fields) {
            return Err(exact_error(Refusal::Source));
        }
        if fields.len() > 64 {
            return Err(exact_error(Refusal::Source));
        }
        rep.exact_guard()?
            .charge_capture(fields.len(), 0, 0)
            .map_err(exact_error)?;
        if fields
            .iter()
            .any(|(k, _)| !k.is_exact_instance_of::<PyString>())
        {
            return Err(exact_error(Refusal::Source));
        }
        if !fields.get_item("model")?.is_some_and(|v| v.is(model))
            || !fields.get_item("repr")?.is_some_and(|v|
                v.is_exact_instance_of::<PyModelRepr>() &&
                v.extract::<PyRef<'_, PyModelRepr>>().is_ok_and(|r| std::ptr::eq(&*r, rep)))
        {
            return Err(exact_error(Refusal::Source));
        }
        let staged = self.staged.as_ref().unwrap();
        let owned = self.owned.as_ref().unwrap();
        if !fields
            .get_item("_label_results")?
            .is_some_and(|v| v.is(staged))
            || !fields
                .get_item("_label_owned_results")?
                .is_some_and(|v| v.is(owned))
            || staged.len() != self.entries.len()
            || self
                .entries
                .iter()
                .enumerate()
                .any(|(i, v)| !staged.get_item(i).is_ok_and(|x| x.is(v)))
        {
            return Err(exact_error(Refusal::Source));
        }
        if !self.terminal && !label_context_get(model.py(),self.variable.as_ref().unwrap())?
            .is(self.operation.as_ref().unwrap())
        {
            return Err(exact_error(Refusal::Source));
        }
        Ok(())
    }
    fn withdraw(&self) {
        // No Python cleanup dispatch. The admitted native wrapper owns terminal cleanup.
    }
    fn prepare(
        &mut self,
        py: Python<'py>,
        rep: &PyModelRepr,
        model: &Bound<'py, PyAny>,
        types: &CaptureTypes<'py>,
    ) -> PyResult<()> {
        if self.operation.is_none(){return Ok(());}
        self.stage_matches(rep, model)?;
        let fields = self.fields.as_ref().unwrap();
        let count = self.entries.len();
        if count == 0 {
            return Ok(());
        }
        self.results = Vec::with_capacity(count);
        self.elapsed = Vec::with_capacity(count);
        for entry in &self.entries {
            let result = entry.get_item(0)?;
            if !result.get_type().is(&types.classes["SolveResult"]) {
                return Err(exact_error(Refusal::Source));
            }
            let dict = label_dictionary(rep, &result, 160)?;
            let stats_raw = dict
                .get_item("solver_stats")?
                .ok_or_else(|| exact_error(Refusal::Source))?;
            if !stats_raw.is_exact_instance_of::<PyDict>() {
                return Err(exact_error(Refusal::Source));
            }
            let stats = stats_raw.downcast_into::<PyDict>()?;
            label_admit_dictionary(rep,&stats,64,16)?;
            if dict.len() > 160
                || stats.len() > 64
                || stats
                    .iter()
                    .any(|(k, _)| !k.is_exact_instance_of::<PyString>())
            {
                return Err(exact_error(Refusal::Source));
            }
            self.results.push(dict);
            self.last = Some(result);
        }
        // All Python callbacks are complete. The remaining point/slot checks,
        // prepared source walk, comparison and reference writes use native APIs.
        for (entry, dict) in self.entries.iter().zip(&self.results) {
            let result = entry.get_item(0)?;
            // A detached dictionary cannot certify the current public object.
            if !result.get_type().is(&types.classes["SolveResult"])
                || !label_dictionary(rep, &result, 160)?.is(dict) {
                return Err(exact_error(Refusal::Source));
            }
            if !label_tuple_complete(rep, &dict)?
                || !dict.get_item("_model")?.is_some_and(|v|v.is(model)){
                return Err(exact_error(Refusal::Source));
            }
            let proof_raw = entry.get_item(1)?;
            let proof = proof_raw.extract::<PyRef<'_, PyLabelRootProof>>()?;
            if !std::sync::Arc::ptr_eq(
                proof.representation.bind(py).borrow().exact_owner()?,
                rep.exact_owner()?,
            ) {
                return Err(exact_error(Refusal::Source));
            }
            let x_raw = dict
                .get_item("x")?
                .ok_or_else(|| exact_error(Refusal::Source))?;
            if !x_raw.is_exact_instance_of::<PyDict>() {
                return Err(exact_error(Refusal::Source));
            }
            let x = x_raw.downcast::<PyDict>()?;
            let point_limit=rep.inner.n_vars.checked_mul(2).and_then(|n|n.checked_add(16))
                .ok_or_else(||exact_error(Refusal::Budget))?;
            label_admit_dictionary(rep,x,point_limit,rep.inner.n_vars)?;
            if x.len() != rep.inner.n_vars
                || x.iter().any(|(k, _)| !k.is_exact_instance_of::<PyString>())
            {
                return Err(exact_error(Refusal::Source));
            }
            let n = rep.inner.n_vars;
            rep.exact_guard()?
                .reserve_label_publication(2 * n + 1, n, n * 8)
                .map_err(exact_error)?;
            let mut point = Vec::with_capacity(n);
            for var in &rep.inner.variables {
                let raw = x
                    .get_item(&var.name)?
                    .ok_or_else(|| exact_error(Refusal::Source))?;
                if !raw.is_exact_instance_of::<numpy::PyUntypedArray>() {
                    return Err(exact_error(Refusal::Source));
                }
                point.push(
                    *raw.downcast::<numpy::PyArray0<f64>>()?
                        .try_readonly()?
                        .as_array()
                        .first()
                        .ok_or_else(|| exact_error(Refusal::Source))?,
                );
            }
            let value = dict
                .get_item("objective")?
                .ok_or_else(|| exact_error(Refusal::Source))?;
            if !value.is_exact_instance_of::<pyo3::types::PyFloat>() {
                return Err(exact_error(Refusal::Source));
            }
            proof
                .proof
                .validate(&mut *rep.exact_guard()?, &point, value.extract()?)
                .map_err(exact_error)?;
            let wall = dict
                .get_item("wall_time")?
                .ok_or_else(|| exact_error(Refusal::Source))?;
            if !wall.is_exact_instance_of::<pyo3::types::PyFloat>() {
                return Err(exact_error(Refusal::Source));
            }
            self.elapsed.push(wall.extract()?);
        }
        let final_flag = fields
            .get_item("_label_publication_final")?
            .ok_or_else(|| exact_error(Refusal::Source))?;
        if !final_flag.is_exact_instance_of::<pyo3::types::PyBool>() {
            return Err(exact_error(Refusal::Source));
        }
        if final_flag.extract::<bool>()? {
            let depth = fields
                .get_item("_scope_depth")?
                .ok_or_else(|| exact_error(Refusal::Source))?;
            if !depth.is_exact_instance_of::<pyo3::types::PyInt>() || depth.extract::<usize>()? != 1
            {
                return Err(exact_error(Refusal::Source));
            }
            let cache = label_dictionary(rep, model, 160)?;
            if !cache
                .get_item("_last_solve_result")?
                .is_some_and(|v| v.is_none() || (self.terminal && self.last.as_ref().is_some_and(|last|v.is(last))))
            {
                return Err(exact_error(Refusal::Source));
            }
            self.cache = Some(cache);
        }
        Ok(())
    }
    fn finish(&self, rep: &PyModelRepr, matches: bool) -> PyResult<bool> {
        // Allocate clock floats before the final check; old slots are strict
        // builtin floats, and the cache slot is exactly None, so decrefs cannot
        // invoke a destructor. Rust retains every dict and result through commit.
        let py = self.results.first().map(|d| d.py());
        let mut times = Vec::with_capacity(self.results.len());
        if let Some(py) = py {
            for elapsed in &self.elapsed {
                times.push(pyo3::types::PyFloat::new(
                    py,
                    elapsed + self.entered.elapsed().as_secs_f64(),
                ));
            }
        }
        if !matches {
            rep.refuse_exact(Refusal::Source);
            return Ok(false);
        }
        rep.exact_guard()?.poll().map_err(exact_error)?;
        for (dict, time) in self.results.iter().zip(times) {
            dict.set_item("wall_time", time)?;
        }
        if let (Some(cache), Some(last)) = (&self.cache, &self.last) {
            cache.set_item("_last_solve_result", last)?;
        }
        // Any expiry during reference writes fails closed; Python withdrawal
        // clears these same objects and the cache before an exception escapes.
        rep.exact_guard()?.poll().map_err(exact_error)?;
        Ok(true)
    }
}

impl PyModelRepr {
    fn retained_label_owner(&self, py: Python<'_>) -> PyResult<Option<LabelOwner>> {
        match self.label_owner.get() {
            None => Ok(None),
            Some(lock) => Ok(lock.lock().map_err(|_| exact_error(Refusal::Source))?
                .as_ref().map(|owner| owner.clone_refs(py))),
        }
    }
    /// Create a PyModelRepr from a `.nl` parse, carrying the recovered
    /// complementarity relations and `x`-segment starting point (crate-internal).
    pub(crate) fn from_parsed_nl(parsed: discopt_core::nl_parser::ParsedNl) -> Self {
        Self {
            exact: OnceLock::new(),
            canonical: OnceLock::new(),
            is_canonical: false,
            source_pins: Vec::new(),
            source_stamp: None,
            source_nodes: Vec::new(),
            source_capture_capacities: None,
            label_owner: OnceLock::new(), label_final_cost:OnceLock::new(),
            inner: parsed.model,
            complementarities: parsed.complementarities,
            initial_point: parsed.initial_point,
            suffixes: parsed
                .suffixes
                .into_iter()
                .map(|sfx| (sfx.kind, sfx.name, sfx.entries))
                .collect(),
            // A repr recovered from a `.nl` parse has no builder rows.
            n_builder_constraints: 0,
        }
    }
}

impl PyModelRepr {
    /// Read-only metadata stays diagnostic until an exact owner exists. Once
    /// attached, exports spend that owner's remaining work without creating one.
    fn attached_guard(&self) -> PyResult<Option<MutexGuard<'_, Context>>> {
        match self.exact.get() {
            None => Ok(None),
            Some(Err(reason)) => Err(exact_error(*reason)),
            Some(Ok(shared)) => {
                let context = shared.lock().map_err(|_| exact_error(Refusal::Source))?;
                context.poll().map_err(exact_error)?;
                Ok(Some(context))
            }
        }
    }
    /// Convert all containers/classes before the final publication check.
    /// Python allocation can run GC callbacks which shorten or refuse this
    /// owner. No owner lock may be held during this conversion.
    fn export_value<'py, T: IntoPyObject<'py>>(
        &self,
        py: Python<'py>,
        value: T,
    ) -> PyResult<PyObject> {
        let output = value.into_py_any(py)?;
        drop(self.attached_guard()?);
        Ok(output)
    }
    fn affine_form(&self, root: usize) -> PyResult<Option<(f64, Vec<(usize, f64)>)>> {
        if self.is_canonical {
            self.exact_guard()?.refuse(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:root ids require the original source representation",
            ));
        }
        match self.exact_guard()?.affine_view(ExprId(root)) {
            Ok(v) => Ok(Some(v)),
            Err(Refusal::NotAffine) => Ok(None),
            Err(e) => Err(exact_error(e)),
        }
    }
    fn reserve_metadata(
        &self,
        ops: usize,
        payload: Option<usize>,
    ) -> PyResult<Option<MutexGuard<'_, Context>>> {
        let mut owner = self.attached_guard()?;
        metadata_charge(&mut owner, ops, payload)?;
        Ok(owner)
    }
    fn require_raw_diagnostic(&self, route: &str) -> PyResult<()> {
        if self.exact.get().is_some() {
            self.refuse_exact(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "exact-affine:SourceRefusal:{route} is a raw diagnostic outside the attached source operation",
            )));
        }
        Ok(())
    }
    fn reject_metadata_index(&self) -> PyErr {
        match self.exact.get() {
            Some(Err(reason)) => return exact_error(*reason),
            Some(Ok(shared)) => match shared.lock() {
                Ok(mut context) => {
                    if let Err(reason) = context.poll() {
                        return exact_error(reason);
                    }
                    context.refuse(Refusal::Source);
                }
                Err(_) => return exact_error(Refusal::Source),
            },
            None => {}
        }
        pyo3::exceptions::PyIndexError::new_err("source metadata index out of range")
    }
    fn check_proof_width(&self, raw: &Bound<'_, PyAny>, expected: usize) -> PyResult<()> {
        // Resolve NumPy's lazy C API before holding the non-reentrant owner.
        let _array_type = raw.py().get_type::<numpy::PyUntypedArray>();
        let mut context = self.exact_guard()?;
        context.poll().map_err(exact_error)?;
        match proof_vector_width(raw) {
            Ok(width) if width == expected => Ok(()),
            _ => {
                context.refuse(Refusal::Source);
                Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "exact-affine:SourceRefusal:proof input requires a source-width builtin list/tuple or immutable float64 vector",
                ))
            }
        }
    }
    /// Copy only a bounded, checked proof input. Caller-owned numerical backend
    /// workspace belongs to the separate evaluate_objective/constraint APIs.
    fn read_proof_vector(
        &self,
        raw: &Bound<'_, PyAny>,
        width: usize,
        finite: bool,
    ) -> PyResult<Vec<f64>> {
        let _array_type = raw.py().get_type::<numpy::PyUntypedArray>();
        copy_proof_vector(self.exact_owner()?, raw, width, finite)
    }
    fn refuse_exact(&self, reason: Refusal) {
        if let Some(Ok(shared)) = self.exact.get() {
            if let Ok(mut context) = shared.lock() {
                context.refuse(reason);
            }
        } else {
            let _ = self.exact.set(Err(reason));
        }
    }
    fn exact_owner(&self) -> PyResult<&SharedContext> {
        self.exact_owner_until(None)
    }
    fn exact_owner_until(&self, deadline: Option<std::time::Instant>) -> PyResult<&SharedContext> {
        LabelReleaseGuard::check()?;
        if !self.complementarities.is_empty() {
            return Err(exact_error(Refusal::Source));
        }
        self.exact
            .get_or_init(|| {
                Context::new(&self.inner, deadline)
                    .map(|c| std::sync::Arc::new(std::sync::Mutex::new(c)))
            })
            .as_ref()
            .map_err(|e| exact_error(*e))
    }
    fn exact_guard(&self) -> PyResult<MutexGuard<'_, Context>> {
        self.exact_owner()?
            .lock()
            .map_err(|_| exact_error(Refusal::Source))
    }
    fn exact_guard_until(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> PyResult<MutexGuard<'_, Context>> {
        let mut context = self
            .exact_owner_until(deadline)?
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?;
        context.set_deadline(deadline);
        context.poll().map_err(exact_error)?;
        Ok(context)
    }
    fn project_exact(
        &self,
        mut bounds: Vec<discopt_core::presolve::fbbt::Interval>,
        max_iter: usize,
        deadline: Option<std::time::Instant>,
    ) -> PyResult<(
        Vec<discopt_core::presolve::fbbt::Interval>,
        Vec<usize>,
        Vec<(usize, String)>,
        bool,
    )> {
        let mut context = self.exact_guard_until(deadline)?;
        if bounds.len() != context.source().n_vars
            || bounds.iter().any(|b| b.lo.is_nan() || b.hi.is_nan())
        {
            context.refuse(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        // An empty incoming box is a domain fact, never a source-row proof.
        if bounds.iter().any(|b| b.lo > b.hi) {
            context.poll().map_err(exact_error)?;
            return Ok((bounds, Vec::new(), Vec::new(), true));
        }
        let mut contradictions = Vec::new();
        let mut refusals = Vec::new();
        let rows = context.source().constraints.len();
        for _ in 0..max_iter {
            let mut changed = 0;
            for row in 0..rows {
                context.poll().map_err(exact_error)?;
                match context.project(row, &mut bounds) {
                    Ok(p) => {
                        changed += p.changes;
                        if p.contradiction {
                            if contradictions.len() == contradictions.capacity() {
                                let next = contradictions
                                    .capacity()
                                    .max(2)
                                    .checked_mul(2)
                                    .ok_or_else(|| exact_error(Refusal::Budget))?;
                                context
                                    .charge_capture(
                                        contradictions.len() + 1,
                                        0,
                                        next * std::mem::size_of::<usize>(),
                                    )
                                    .map_err(exact_error)?;
                                contradictions.reserve_exact(next - contradictions.len());
                            }
                            contradictions.push(row);
                            break;
                        }
                    }
                    Err(Refusal::NotAffine) => {}
                    Err(Refusal::Budget) => return Err(exact_error(Refusal::Budget)),
                    Err(e) => {
                        if refusals.len() == refusals.capacity() {
                            let next = refusals
                                .capacity()
                                .max(2)
                                .checked_mul(2)
                                .ok_or_else(|| exact_error(Refusal::Budget))?;
                            context
                                .charge_capture(
                                    refusals.len() + 1,
                                    0,
                                    next * std::mem::size_of::<(usize, String)>(),
                                )
                                .map_err(exact_error)?;
                            refusals.reserve_exact(next - refusals.len());
                        }
                        context.charge_capture(1, 0, 32).map_err(exact_error)?;
                        refusals.push((row, format!("{e:?}")));
                    }
                }
            }
            if !contradictions.is_empty() || changed == 0 {
                break;
            }
        }
        context.poll().map_err(exact_error)?;
        Ok((bounds, contradictions, refusals, false))
    }
    fn canonical_data(&self) -> PyResult<&(ModelRepr, Vec<ExprId>)> {
        self.exact_guard()?.poll().map_err(exact_error)?;
        self.canonical
            .get_or_init(|| {
                self.exact_owner()
                    .map_err(|_| Refusal::Source)?
                    .lock()
                    .map_err(|_| Refusal::Source)?
                    .canonical_model()
            })
            .as_ref()
            .map_err(|e| exact_error(*e))
    }
    fn numerical_model(&self) -> PyResult<&ModelRepr> {
        self.exact_guard()?.poll().map_err(exact_error)?;
        if self.is_canonical {
            Ok(&self.inner)
        } else {
            Ok(&self.canonical_data()?.0)
        }
    }
    fn reserve_model_clone(&self, model: &ModelRepr) -> PyResult<()> {
        let mut context = self.exact_guard()?;
        reserve_model_copy(&mut context, model)
    }
    fn clone_model(&self, model: &ModelRepr) -> PyResult<ModelRepr> {
        self.reserve_model_clone(model)?;
        Ok(model.clone())
    }
    fn shared_view(&self, py: Python<'_>, inner: ModelRepr) -> PyResult<Self> {
        {
            let mut context = self.exact_guard()?;
            let payload = std::mem::size_of::<PyModelRepr>()
                + self.source_pins.len() * std::mem::size_of::<Py<PyAny>>()
                + self.source_stamp.as_ref().map_or(0, Vec::len)
                + self.source_nodes.len() * std::mem::size_of::<(usize, usize)>()
                + self.complementarities.len() * std::mem::size_of::<ComplementarityRepr>()
                + self.initial_point.len() * std::mem::size_of::<(usize, f64)>();
            context.charge_capture(1, 0, payload).map_err(exact_error)?;
            let Some(suffix_bytes) = self
                .suffixes
                .len()
                .checked_mul(std::mem::size_of::<NlSuffixEntry>())
            else {
                context.refuse(Refusal::Budget);
                return Err(exact_error(Refusal::Budget));
            };
            context
                .charge_capture(self.suffixes.len(), 0, suffix_bytes)
                .map_err(exact_error)?;
            for (_, name, entries) in &self.suffixes {
                let Some(bytes) = entries
                    .len()
                    .checked_mul(std::mem::size_of::<(usize, f64)>())
                    .and_then(|n| n.checked_add(name.len()))
                else {
                    context.refuse(Refusal::Budget);
                    return Err(exact_error(Refusal::Budget));
                };
                context
                    .charge_capture(entries.len(), 0, bytes)
                    .map_err(exact_error)?;
            }
        }
        let exact = OnceLock::new();
        let _ = exact.set(Ok(self.exact_owner()?.clone()));
        Ok(Self {
            inner,
            exact,
            canonical: OnceLock::new(),
            is_canonical: false,
            source_pins: self.source_pins.iter().map(|p| p.clone_ref(py)).collect(),
            source_stamp: self.source_stamp.clone(),
            source_nodes: self.source_nodes.clone(),
            source_capture_capacities: self.source_capture_capacities,
            label_owner: OnceLock::new(), label_final_cost:OnceLock::new(),
            complementarities: self.complementarities.clone(),
            n_builder_constraints: self.n_builder_constraints,
            initial_point: self.initial_point.clone(),
            suffixes: self.suffixes.clone(),
        })
    }
    fn affine_source_root(&self, row: Option<usize>) -> PyResult<ExprId> {
        let context = self.exact_guard()?;
        match row {
            None => Ok(context.source().objective),
            Some(i) => context
                .source()
                .constraints
                .get(i)
                .map(|c| c.body)
                .ok_or_else(|| {
                    pyo3::exceptions::PyIndexError::new_err("constraint index out of range")
                }),
        }
    }
}

impl PyModelRepr {
    fn source_matches_native<'py>(&self, py: Python<'py>, model: &Bound<'py, PyAny>,
        _label_expected: Option<&Bound<'py, PyTuple>>, terminal:bool,
    ) -> PyResult<bool> {
        let entered = std::time::Instant::now();
        let _gc = CaptureGcGuard::new(py);
        self.exact_guard()?
            .charge_capture(128, 0, 8192)
            .map_err(exact_error)?;
        let mut publication = LabelPublication::capture(py, self, entered, _label_expected,terminal).map_err(|error| {
            self.refuse_exact(Refusal::Source);
            error
        })?;
        let result = (|| -> PyResult<bool> {
            let types = CaptureTypes::new(py)?;
            if let Some(lock)=self.label_owner.get(){
                let mut guard=lock.lock().map_err(|_|exact_error(Refusal::Source))?;
                if let Some(owner)=guard.as_mut(){
                    for value in types.classes.values(){label_retire(py,owner,value)?;}
                    for value in [&types.array_type,&types.continuous_member,&types.binary_member,
                        &types.integer_member,&types.minimize_member,&types.maximize_member]{label_retire(py,owner,value)?;}
                }
            }
            publication.prepare(py, self, model, &types)?;
            let expected = self
                .source_stamp
                .as_ref()
                .ok_or_else(|| exact_error(Refusal::Source))?;
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            context
                .charge_capture(self.inner.variables.len() * 3, 0, 0)
                .map_err(exact_error)?;
            let original = context.source();
            let mut original_domain = self.inner.variables.len() == original.variables.len();
            for (view, source) in self.inner.variables.iter().zip(&original.variables) {
                context.poll().map_err(exact_error)?;
                original_domain &= view.lb.len() == source.lb.len()
                    && view.ub.len() == source.ub.len()
                    && view
                        .lb
                        .iter()
                        .zip(&source.lb)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    && view
                        .ub
                        .iter()
                        .zip(&source.ub)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
            }
            if !original_domain {
                context.refuse(Refusal::Source);
                return Ok(false);
            }
            // This validation spends the original allowance, including before every
            // bounded traversal allocation. It creates no new exact owner.
            drop(context);
            let candidate = match capture_scalar_source(
                py,
                model,
                None,
                Some(self.exact_owner()?.clone()),
                Some(&types),
            ) {
                Ok(candidate) => candidate,
                Err(error) => {
                    // Failed revalidation invalidates this operation. Preserve a
                    // previously latched resource reason; otherwise mark the source
                    // unavailable while returning the precise capture exception.
                    self.refuse_exact(Refusal::Source);
                    return Err(error);
                }
            };
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            let matches = &candidate.stamp == expected;
            context.poll().map_err(exact_error)?;
            if !matches {
                context.refuse(Refusal::Source);
            }
            drop(context);
            publication.finish(self, matches)
        })();
        if !matches!(&result, Ok(true)) {
            self.refuse_exact(Refusal::Source);
            publication.withdraw();
        }
        result
    }

}

#[pymethods]
impl PyModelRepr {
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError>{
        for p in &self.source_pins{visit.call(p)?;}
        if let Some(lock)=self.label_owner.get(){
            if let Ok(guard)=lock.lock(){
                if let Some(o)=guard.as_ref(){
                    visit.call(&o.operation)?;visit.call(&o.fields)?;visit.call(&o.staged)?;
                    visit.call(&o.owned)?;visit.call(&o.model)?;
                    if let Ok(arena)=o.retired.lock(){for v in arena.slots.iter().flatten(){visit.call(v)?;}}
                }
            }
        }Ok(())
    }
    fn __clear__(&mut self,py:Python<'_>){self.clear_refs(py);}
    #[staticmethod]
    fn _install_label_slots(py:Python<'_>,model:&Bound<'_,PyAny>,operation:&Bound<'_,PyAny>,variable:&Bound<'_,PyAny>,namespace:&Bound<'_,PyDict>)->PyResult<()>{
        let _gc=CaptureGcGuard::new(py);
        if let Some(s)=LABEL_SLOTS.get(){
            if !s.model_class.bind(py).is(model) || !s.operation_class.bind(py).is(operation)
                || !LABEL_VARIABLE.get().unwrap().bind(py).is(variable){return Err(exact_error(Refusal::Source));}
            return Ok(());
        }
        let mm=model.getattr("_native_label_owner")?;
        let om=operation.getattr("_native_label_owner")?;
        // Original builtin descriptors are retained privately. Their special
        // methods cannot be replaced through either instance's __dict__.
        // Never trust mutable Python module exports before a raw C cast.
        unsafe{
            if pyo3::ffi::Py_TYPE(model.as_ptr())!=std::ptr::addr_of_mut!(pyo3::ffi::PyType_Type)
                || pyo3::ffi::Py_TYPE(operation.as_ptr())!=std::ptr::addr_of_mut!(pyo3::ffi::PyType_Type)
                || pyo3::ffi::Py_TYPE(mm.as_ptr())!=std::ptr::addr_of_mut!(pyo3::ffi::PyMemberDescr_Type)
                || pyo3::ffi::Py_TYPE(om.as_ptr())!=std::ptr::addr_of_mut!(pyo3::ffi::PyMemberDescr_Type)
                || pyo3::ffi::Py_TYPE(variable.as_ptr())!=std::ptr::addr_of_mut!(LABEL_CONTEXTVAR_TYPE){
                return Err(exact_error(Refusal::Source));
            }
        }
        // Move fixed class/type initialization out of per-request accounting.
        let _=py.get_type::<LabelScope>();
        let _=py.get_type::<LabelReadOnlySlot>();
        seal_label_member(model,&mm)?;
        seal_label_member(operation,&om)?;
        LABEL_SLOTS.set(LabelSlotBinding{model_class:model.clone().unbind(),model_member:mm.unbind(),
            operation_class:operation.clone().unbind(),operation_member:om.unbind(),namespace:namespace.clone().unbind()})
            .map_err(|_|exact_error(Refusal::Source))?;
        LABEL_VARIABLE.set(variable.clone().unbind()).map_err(|_|exact_error(Refusal::Source))?;
        model.setattr("_native_label_owner",Py::new(py,LabelReadOnlySlot)?)?;
        operation.setattr("_native_label_owner",Py::new(py,LabelReadOnlySlot)?)?;
        Ok(())
    }
    #[staticmethod]
    fn _label_scope(py:Python<'_>,model:&Bound<'_,PyAny>,time_limit:Option<f64>)->PyResult<Py<LabelScope>>{
        LabelReleaseGuard::check()?;
        let variable=LABEL_VARIABLE.get().ok_or_else(||exact_error(Refusal::Source))?;
        // Include requests during initial capture in the same eventual owner
        // account, before a representation or Python owner dictionary exists.
        if let Some(root)=label_active_root(py)?{
            let representation=root.borrow(py).representation.as_ref().map(|v|v.clone_ref(py));
            if let Some(rep)=representation{
                if let Some(lock)=rep.bind(py).borrow().label_owner.get(){
                    if let Some(owner)=lock.lock().map_err(|_|exact_error(Refusal::Source))?.as_mut(){
                        owner.attempts.request();
                    }
                }
            }else{root.borrow_mut(py).pending.request();}
        }
        Ok(Py::new(py,LabelScope{model:model.clone().unbind(),variable:variable.clone_ref(py),manager:None,
            operation:None,representation:None,teardown:None,close_failure:None,token:None,limit:time_limit,cell:None,
            entered:false,closed:false,constructor_ready:false,capture_ready:false,root:false,
            pending:LabelAttemptCost{requested:1,admitted:0,overflow:false},native_thread:std::thread::current().id()})?)
    }
    #[staticmethod]
    fn _label_operation_rep(py:Python<'_>,operation:&Bound<'_,PyAny>)->PyResult<PyObject>{
        Ok(label_slot_read(py,operation,false)?.unbind())
    }
    #[staticmethod]
    fn _set_label_active(py:Python<'_>,scope:&Bound<'_,LabelScope>,operation:&Bound<'_,PyAny>)->PyResult<PyObject>{
        let variable=LABEL_VARIABLE.get().ok_or_else(||exact_error(Refusal::Source))?.bind(py);
        if scope.borrow().cell.is_none() || !scope.borrow().operation.as_ref().is_some_and(|v|v.bind(py).is(operation)){
            return Err(exact_error(Refusal::Source));
        }
        let raw=unsafe{label_ffi_context_set(variable.as_ptr(),operation.as_ptr())};
        let token=unsafe{Bound::<PyAny>::from_owned_ptr_or_err(py,raw)?};
        scope.borrow_mut().token=Some(token.clone().unbind());
        Ok(token.unbind())
    }
    #[staticmethod]
    fn _label_constructor_guard(py:Python<'_>,model:&Bound<'_,PyAny>,permit:&Bound<'_,PyAny>)->PyResult<()>{
        if !permit.is_exact_instance_of::<LabelScope>() || !label_slot_read(py,model,true)?.is(permit){
            return Err(exact_error(Refusal::Source));
        }
        let scope=permit.extract::<Py<LabelScope>>()?;
        let mut s=scope.borrow_mut(py);
        if !s.root || !s.constructor_ready || !s.model.bind(py).is(model){return Err(exact_error(Refusal::Source));}
        s.constructor_ready=false;s.capture_ready=true;Ok(())
    }
    fn _admit_label_scope(&self,py:Python<'_>,scope:&Bound<'_,LabelScope>)->PyResult<()>{
        let _gc=CaptureGcGuard::new(py);
        if !scope.borrow().entered || scope.borrow().closed
            || scope.borrow().native_thread!=std::thread::current().id(){
            return Err(exact_error(Refusal::Source));
        }
        if scope.borrow().cell.is_some(){
            return if scope.borrow().representation.as_ref().is_some_and(|r|std::ptr::eq(&*r.bind(py).borrow(),self)){
                Ok(())
            }else{Err(exact_error(Refusal::Source))};
        }
        let mut lock=self.label_owner.get().ok_or_else(||exact_error(Refusal::Source))?
            .lock().map_err(|_|exact_error(Refusal::Source))?;
        let owner=lock.as_mut().ok_or_else(||exact_error(Refusal::Source))?;
        owner.context.lock().map_err(|_|exact_error(Refusal::Source))?.poll().map_err(exact_error)?;
        if !owner.model.bind(py).is(scope.borrow().model.bind(py)) || !owner.owned.bind(py).is_empty()
            || !raw_dictionary(owner.operation.bind(py))?.is(owner.fields.bind(py)){
            owner.context.lock().map_err(|_|exact_error(Refusal::Source))?.refuse(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let fields=owner.fields.bind(py);
        let expected=if owner.depth==0{1}else{owner.depth};
        if !fields.get_item("_scope_depth")?.is_some_and(|d|d.is_exact_instance_of::<pyo3::types::PyInt>()
            && d.extract::<usize>().is_ok_and(|d|d==expected)){
            return Err(exact_error(Refusal::Source));
        }
        if !fields.get_item("operation_reuse_count")?.is_some_and(|d|d.is_exact_instance_of::<pyo3::types::PyInt>()){
            return Err(exact_error(Refusal::Source));
        }
        let id=owner.admit(py,true)?;
        let rep=label_slot_read(py,owner.model.bind(py),true)?.extract::<Py<PyModelRepr>>()?;
        let mut s=scope.borrow_mut();s.cell=Some(id);s.operation=Some(owner.operation.clone_ref(py));s.representation=Some(rep);
        Ok(())
    }
    fn _publish_label_boundary(&self,py:Python<'_>,operation:&Bound<'_,PyAny>,final_flag:bool,model:&Bound<'_,PyAny>)->PyResult<()>{
        let id={
            let _gc=CaptureGcGuard::new(py);
            let mut lock=self.label_owner.get().ok_or_else(||exact_error(Refusal::Source))?
                .lock().map_err(|_|exact_error(Refusal::Source))?;
            let owner=lock.as_mut().ok_or_else(||exact_error(Refusal::Source))?;
            owner.attempts.request();
            if !owner.operation.bind(py).is(operation)||!owner.model.bind(py).is(model)||owner.depth==0{
                return Err(exact_error(Refusal::Source));
            }
            owner.admit(py,false)?
        };
        // Preparation and destruction of its return value precede the final
        // native check. Python preparation cannot certify its own later state.
        let callback=operation.call_method1("_prepare_label_publication",(final_flag,))
            .map(|value| drop(value));
        let _gc=CaptureGcGuard::new(py);
        let checked=callback.and_then(|_| {
            let expected=self._label_expected(py)?;
            let expected_tuple=match expected.as_ref(){
                Some(value)=>Some(value.bind(py).downcast::<PyTuple>()?),
                None=>None,
            };
            if self.source_matches(py,model,expected_tuple)? {Ok(())}
            else {
                // Preserve the Python source-change exception contract. Create
                // it before failure retention/withdrawal, never after delivery.
                let error=label_callback(py,"SourceRefusal")?
                    .call1(("source changed during the operation",))?;
                Err(PyErr::from_value(error))
            }
        });
        let mut owner=self.label_owner.get().unwrap().lock().map_err(|_|exact_error(Refusal::Source))?
            .take().ok_or_else(||exact_error(Refusal::Source))?;
        let terminal=(||{
            if let Err(error)=&checked{
                self.refuse_exact(Refusal::Source);
                retain_label_failure(py,&mut owner,error.value_bound(py))?;
                withdraw_label_owner(py,&mut owner)?;
            }owner.consume(id)
        })();
        *self.label_owner.get().unwrap().lock().map_err(|_|exact_error(Refusal::Source))?=Some(owner);
        checked?;terminal
    }
    fn _label_accounting(&self,py:Python<'_>)->PyResult<PyObject>{
        // clone_refs intentionally omits the cell vector. Snapshot its live
        // length while locked, then release the lock before Python allocation.
        let (owner,outstanding_cells)=match self.label_owner.get(){
            None=>(None,0),
            Some(lock)=>{
                let live=lock.lock().map_err(|_|exact_error(Refusal::Source))?;
                (live.as_ref().map(|o|o.clone_refs(py)),
                 live.as_ref().map_or(0,|o|o.cells.len()))
            },
        };
        let cost=owner.as_ref().map(|o|o.attempts).or_else(||self.label_final_cost.get().copied())
            .ok_or_else(||exact_error(Refusal::Source))?;
        let d=PyDict::new(py);
        let overhead=cost.requested.checked_mul(8192+24*128);
        d.set_item("requested_known_lower_bound",cost.requested)?;
        d.set_item("admitted_scopes_known_lower_bound",cost.admitted)?;
        d.set_item("aggregate_representable",!cost.overflow && overhead.is_some())?;
        d.set_item("overflow",cost.overflow || overhead.is_none())?;
        d.set_item("pre_entry_schedule",(10_000u64,24u64,8192u64))?;
        d.set_item("pre_entry_total_payload_lower_bound",overhead.unwrap_or(u64::MAX))?;
        d.set_item("runtime_cost_qualified",false)?;
        if let Some(o)=owner.as_ref().filter(|o|!o.completed){
            d.set_item("scope_depth",o.depth)?;d.set_item("outstanding_cells",outstanding_cells)?;
            d.set_item("retirement_capacity",o.retired.lock().map_err(|_|exact_error(Refusal::Source))?.slots.len())?;
        }
        Ok(d.into_any().unbind())
    }

    fn _admit_label_telemetry(&self,py:Python<'_>,result:&Bound<'_,PyAny>)->PyResult<()>{
        let _gc=CaptureGcGuard::new(py);
        let dict=label_dictionary(self,result,160)?;
        let stats=dict.get_item("solver_stats")?.ok_or_else(||exact_error(Refusal::Source))?;
        let stats=stats.downcast::<PyDict>()?;
        label_admit_dictionary(self,stats,64,8)
    }
    #[staticmethod]
    fn _label_tuple_complete(py:Python<'_>,result:&Bound<'_,PyAny>)->PyResult<bool>{
        let _gc=CaptureGcGuard::new(py);
        let dict=raw_dictionary(result)?;
        let model=dict.get_item("_model")?.ok_or_else(||exact_error(Refusal::Source))?;
        let raw=label_slot_read(py,&model,true)?;
        let rep=raw.extract::<PyRef<'_,PyModelRepr>>()?;
        label_tuple_complete(&rep,&dict)
    }
    fn _validate_label_result(&self,py:Python<'_>,result:&Bound<'_,PyAny>,operation:&Bound<'_,PyAny>,
        proof:&Bound<'_,PyAny>)->PyResult<bool>{
        let _gc=CaptureGcGuard::new(py);
        let owner=self.retained_label_owner(py)?.ok_or_else(||exact_error(Refusal::Source))?;
        if owner.completed || !owner.operation.bind(py).is(operation)
            || !label_context_get(py,LABEL_VARIABLE.get().unwrap().bind(py))?.is(operation){return Err(exact_error(Refusal::Source));}
        let dict=label_dictionary(self,result,160)?;
        if !dict.get_item("_model")?.is_some_and(|v|v.is(owner.model.bind(py)))
            || !label_tuple_complete(self,&dict)?{return Ok(false);}
        let proof=proof.extract::<PyRef<'_,PyLabelRootProof>>()?;
        if !std::ptr::eq(&*proof.representation.bind(py).borrow(),self){return Err(exact_error(Refusal::Source));}
        let x=dict.get_item("x")?.ok_or_else(||exact_error(Refusal::Source))?;
        let x=x.downcast::<PyDict>()?;
        label_admit_dictionary(self,x,2*self.inner.n_vars+16,self.inner.n_vars)?;
        if x.len()!=self.inner.n_vars{return Ok(false);}
        self.exact_guard()?.reserve_label_publication(self.inner.n_vars+1,self.inner.n_vars,self.inner.n_vars*8).map_err(exact_error)?;
        let mut point=Vec::with_capacity(self.inner.n_vars);
        for var in &self.inner.variables{
            let raw=x.get_item(&var.name)?.ok_or_else(||exact_error(Refusal::Source))?;
            if !raw.is_exact_instance_of::<numpy::PyUntypedArray>(){return Ok(false);}
            point.push(*raw.downcast::<numpy::PyArray0<f64>>()?.try_readonly()?.as_array().first().ok_or_else(||exact_error(Refusal::Source))?);
        }
        let value=dict.get_item("objective")?.unwrap().extract::<f64>()?;
        proof.proof.validate(&mut *self.exact_guard()?,&point,value).map_err(exact_error)?;
        Ok(true)
    }
    /// Bind once, before the operation is exposed to Python work.
    fn _pin_label_owner(&self, py: Python<'_>, operation: &Bound<'_, PyAny>,
        model: &Bound<'_, PyAny>) -> PyResult<()> {
        let _gc = CaptureGcGuard::new(py);
        let permit=label_slot_read(py,model,true)?;
        if !permit.is_exact_instance_of::<LabelScope>(){return Err(exact_error(Refusal::Source));}
        let construction=permit.extract::<Py<LabelScope>>()?;
        if !construction.borrow(py).root || construction.borrow(py).closed
            || construction.borrow(py).cell.is_some()
            || construction.borrow(py).constructor_ready || construction.borrow(py).capture_ready {
            return Err(exact_error(Refusal::Source));
        }
        // Preserve the existing single association edge. Logical cleanup
        // slots use the entry API, including its separate modeled payload.
        self.exact_guard()?.charge_capture(0, 1, 0).map_err(exact_error)?;
        // One bounded model namespace (164 slots) and operation namespace
        // (64 copied keys plus five retained/failure fields, rounded to72),
        // plus72 slots for the original exception's bounded retention namespace.
        self.exact_guard()?.reserve_label_publication(64 + 160 + 64 + 64, 164 + 72 + 72,
            std::mem::size_of::<LabelOwner>() + (164 + 72 + 72) * 128)
            .map_err(exact_error)?;
        let fields = label_dictionary(self, operation, 64)?;
        let staged = fields.get_item("_label_results")?
            .ok_or_else(|| exact_error(Refusal::Source))?.downcast_into::<PyList>()?;
        let owned = fields.get_item("_label_owned_results")?
            .ok_or_else(|| exact_error(Refusal::Source))?.downcast_into::<PyTuple>()?;
        if !staged.is_empty() || !owned.is_empty()
            || !fields.get_item("model")?.is_some_and(|v| v.is(model))
            || !fields.get_item("repr")?.is_some_and(|v|
                v.extract::<PyRef<'_, PyModelRepr>>().is_ok_and(|r| std::ptr::eq(&*r, self))) {
            return Err(exact_error(Refusal::Source));
        }
        self.exact_guard()?.reserve_label_publication(64,4,512).map_err(exact_error)?;
        let retired=std::sync::Arc::new(std::sync::Mutex::new(LabelArena{
            slots:vec![Some(fields.clone().into_any().unbind()),Some(staged.clone().into_any().unbind()),
                Some(owned.clone().into_any().unbind())],used:3}));
        let context=self.exact_owner()?.clone();
        self.label_owner.set(std::sync::Mutex::new(Some(LabelOwner {
            operation: operation.clone().unbind(), fields: fields.unbind(),
            staged: staged.unbind(), owned: owned.unbind(), model: model.clone().unbind(), context,
            retired,completed:false,cells:Vec::new(),next_cell:0,depth:0,
            attempts:construction.borrow(py).pending,
            terminating:false,native_thread:std::thread::current().id(),
        }))).map_err(|_| exact_error(Refusal::Source))?;
        let association=label_slot_read(py,model,true)?;
        let scope=association.extract::<Py<LabelScope>>()?;
        let raw_rep=fields_placeholder_rep(operation)?;
        label_slot_write(py,operation,false,&raw_rep)?;
        label_slot_write(py,model,true,&raw_rep)?;
        {let mut s=scope.borrow_mut(py);s.representation=Some(raw_rep.extract()?);s.operation=Some(operation.clone().unbind());}
        Ok(())
    }
    /// Stage under the native GIL/GC boundary before dispatcher telemetry.
    fn _stage_label(&self, py: Python<'_>, operation: &Bound<'_, PyAny>,
        result: &Bound<'_, PyAny>, proof: &Bound<'_, PyAny>, started: &Bound<'_, PyAny>
    ) -> PyResult<()> {
        let _gc = CaptureGcGuard::new(py);
        {
            let mut lock=self.label_owner.get().ok_or_else(||exact_error(Refusal::Source))?
                .lock().map_err(|_|exact_error(Refusal::Source))?;
            let owner=lock.as_mut().ok_or_else(||exact_error(Refusal::Source))?;
            owner.attempts.request();
            owner.extend_stage(py)?;
        }
        // Each staged result can fail before publication capture. Reserve its
        // fixed strong-withdrawal namespace/statistics here, not only later.
        self.exact_guard()?.reserve_label_publication(256 + 48, 1 + 48, 1024 + 48 * 128).map_err(exact_error)?;
        let owner = self.retained_label_owner(py)?
            .ok_or_else(|| exact_error(Refusal::Source))?;
        let fields = label_dictionary(self, operation, 64)?;
        let (_, current) = label_operation(py)?;
        if !current.is(operation) || !operation.is(owner.operation.bind(py))
            || !fields.is(owner.fields.bind(py))
            || !fields.get_item("_label_results")?.is_some_and(|v| v.is(owner.staged.bind(py)))
            || !fields.get_item("_label_owned_results")?.is_some_and(|v| v.is(owner.owned.bind(py)))
            || !started.is_exact_instance_of::<pyo3::types::PyFloat>()
            || !proof.is_exact_instance_of::<PyLabelRootProof>() {
            return Err(exact_error(Refusal::Source));
        }
        let native = proof.extract::<PyRef<'_, PyLabelRootProof>>()?;
        if !std::ptr::eq(&*native.representation.bind(py).borrow(), self) {
            return Err(exact_error(Refusal::Source));
        }
        let count = owner.owned.bind(py).len();
        if owner.staged.bind(py).len() != count
            || owner.owned.bind(py).iter().enumerate()
                .any(|(i,v)| !owner.staged.bind(py).get_item(i).is_ok_and(|x| x.is(&v))) {
            return Err(exact_error(Refusal::Source));
        }
        self.exact_guard()?.charge_capture(32 + count, 0, 512 + 64 * count).map_err(exact_error)?;
        let entry = PyTuple::new(py, [result, proof, started])?;
        let mut items = Vec::with_capacity(count + 1);
        items.extend(owner.owned.bind(py).iter());
        items.push(entry.clone().into_any());
        let owned = PyTuple::new(py, items)?;
        // Retain before writing either mutable inspection field.
        self.label_owner.get().unwrap().lock().map_err(|_| exact_error(Refusal::Source))?
            .as_mut().ok_or_else(|| exact_error(Refusal::Source))?.owned = owned.clone().unbind();
        fields.set_item("_label_owned_results", &owned)?;
        owner.staged.bind(py).append(entry)?;
        Ok(())
    }
    /// Snapshot original associations even when mutable stage fields disappeared.
    fn _label_expected(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let _gc = CaptureGcGuard::new(py);
        let Some(owner) = self.retained_label_owner(py)? else { return Ok(None); };
        if owner.completed || owner.owned.bind(py).is_empty() { return Ok(None); }
        self.exact_guard()?.charge_capture(64, 0, 128).map_err(exact_error)?;
        Ok(Some(PyTuple::new(py, [
            owner.operation.bind(py), owner.fields.bind(py).as_any(),
            owner.staged.bind(py).as_any(), owner.owned.bind(py).as_any(),
        ])?.into_any().unbind()))
    }
    fn _withdraw_label_owner(&self,_py:Python<'_>,_reason:&Bound<'_,PyAny>)->PyResult<()> {
        if let Some(lock)=self.label_owner.get(){
            if let Some(owner)=lock.lock().map_err(|_|exact_error(Refusal::Source))?.as_mut(){owner.attempts.request();}
        }
        self.refuse_exact(Refusal::Source);Ok(())
    }
    fn _release_label_owner(&self,_py:Python<'_>)->PyResult<()> {
        // Actual detach belongs to the native wrapper after generator teardown.
        if let Some(lock)=self.label_owner.get(){
            if let Some(owner)=lock.lock().map_err(|_|exact_error(Refusal::Source))?.as_mut(){owner.attempts.request();}
        }
        self.exact_guard()?.charge_capture(32,0,0).map_err(exact_error)
    }
    /// Start or tighten an operation deadline. Repeated calls never renew work.
    #[pyo3(signature=(time_limit=None))]
    fn begin_exact(&self, time_limit: Option<f64>) -> PyResult<()> {
        let deadline = exact_deadline(time_limit).map_err(|error| {
            self.refuse_exact(Refusal::Source);
            error
        })?;
        drop(self.exact_guard_until(deadline)?);
        Ok(())
    }
    /// Native source identities pinned by this capture; values are original ids.
    fn source_objects(&self, py: Python<'_>) -> PyResult<PyObject> {
        let owner = self.reserve_metadata(
            self.source_nodes.len(),
            self.source_nodes
                .len()
                .checked_mul(std::mem::size_of::<(usize, usize)>() + 256)
                .and_then(|n| n.checked_add(512)),
        )?;
        let objects = self.source_nodes.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, objects)
    }

    /// An admitted exact source affine form. Nonlinear structure alone returns None.
    fn exact_affine(&self, py: Python<'_>, root: usize) -> PyResult<PyObject> {
        let form = self.affine_form(root)?;
        self.export_value(py, form)
    }
    fn exact_row_view(&self, py: Python<'_>, row: usize) -> PyResult<PyObject> {
        let result = match self.exact_guard()?.exact_row_view(row) {
            Ok(v) => Ok(Some(v)),
            Err(Refusal::NotAffine) => Ok(None),
            Err(e) => Err(exact_error(e)),
        }?;
        self.export_value(py, result)
    }
    /// Objective-only original-coordinate convex diagonal view, or None for
    /// unsupported structure. Strong refusal remains on the common owner.
    fn exact_diagonal(&self, py: Python<'_>) -> PyResult<PyObject> {
        if self.is_canonical {
            self.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let result = match self.exact_guard()?.diagonal_view() {
            Ok(v) => Some(v),
            Err(Refusal::NotAffine) => None,
            Err(e) => return Err(exact_error(e)),
        };
        self.export_value(py, result)
    }
    fn diagonal_value(&self, point: &Bound<'_, PyAny>) -> PyResult<f64> {
        if self.is_canonical {
            self.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let width = self.exact_guard()?.source().n_vars;
        let point = self.read_proof_vector(point, width, true)?;
        let value = self
            .exact_guard()?
            .diagonal_value(&point)
            .map_err(exact_error)?;
        self.exact_guard()?.poll().map_err(exact_error)?;
        Ok(value)
    }
    /// Reserve route-owned numerical buffers and backend dense conversions
    /// before allocation. No separate budget or renewed deadline is created.
    fn reserve_exact_work(&self, ops: usize, payload: usize) -> PyResult<()> {
        self.exact_guard()?
            .charge_capture(ops, 0, payload)
            .map_err(exact_error)
    }
    fn exact_value(&self, root: usize, point: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if self.is_canonical {
            self.exact_guard()?.refuse(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:root ids require the original source representation",
            ));
        }
        let width = {
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            if root >= context.source().arena.len() {
                context.refuse(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
            context.source().n_vars
        };
        let py = point.py();
        let point = self.read_proof_vector(point, width, true)?;
        let result = match self.exact_guard()?.point_value(ExprId(root), &point) {
            Ok(v) => Ok(Some(v)),
            Err(Refusal::NotAffine) => Ok(None),
            Err(e) => Err(exact_error(e)),
        }?;
        self.export_value(py, result)
    }
    fn exact_row(&self, row: usize, point: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let width = {
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            if row >= context.source().constraints.len() {
                context.refuse(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
            context.source().n_vars
        };
        let py = point.py();
        let point = self.read_proof_vector(point, width, true)?;
        let result = match self.exact_guard()?.point_row(row, &point) {
            Ok(v) => Ok(Some(v)),
            Err(Refusal::NotAffine) => Ok(None),
            Err(e) => Err(exact_error(e)),
        }?;
        self.export_value(py, result)
    }
    /// Check a finite point on an authenticated original objective/row root.
    /// None means invalid or unsupported point, never a model infeasibility proof.
    fn checked_value(&self, root: usize, point: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        if self.is_canonical {
            self.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let width = {
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            let objective = context.source().objective;
            if ExprId(root) != objective {
                let rows = context.source().constraints.len();
                context.charge_capture(rows, 0, 0).map_err(exact_error)?;
                let mut found = false;
                for i in 0..rows {
                    let body = context.source().constraints[i].body;
                    context.poll().map_err(exact_error)?;
                    if body == ExprId(root) {
                        found = true;
                        break;
                    }
                }
                if !found {
                    context.refuse(Refusal::Source);
                    return Err(exact_error(Refusal::Source));
                }
            }
            context.source().n_vars
        };
        let py = point.py();
        let point = self.read_proof_vector(point, width, true)?;
        let value = self
            .exact_guard()?
            .checked_value(ExprId(root), &point)
            .map_err(exact_error)?;
        self.export_value(py, value)
    }
    /// Canonical detached numeric source with original row/column slots retained.
    fn canonical_repr(&self, py: Python<'_>) -> PyResult<PyObject> {
        let (model, map) = self.canonical_data()?;
        self.exact_guard()?
            .charge_capture(map.len(), 0, map.len() * std::mem::size_of::<usize>())
            .map_err(exact_error)?;
        let mut view = self.shared_view(py, self.clone_model(model)?)?;
        view.is_canonical = true;
        let roots: Vec<_> = map.iter().map(|r| r.0).collect();
        self.export_value(py, (view, roots))
    }
    /// Complete original-source root proof, never a caller-supplied certificate.
    #[pyo3(signature = (publication_scopes=1))]
    fn exact_label_root(
        slf: Py<Self>,
        py: Python<'_>,
        publication_scopes: usize,
    ) -> PyResult<Option<Py<PyLabelRootProof>>> {
        // Cost metadata must describe this actual active Operation. A caller
        // cannot understate its enclosing publication depth to admit storage.
        {
            let rep = slf.borrow(py);
            rep.exact_guard()?
                .charge_capture(16, 0, 8 * 128)
                .map_err(exact_error)?;
            let active = py
                .import("discopt._source_capture")?
                .getattr("_active_operation")?
                .call0()?;
            let actual = if active.is_none() {
                1
            } else {
                let fields = raw_dictionary(&active)?;
                let original = fields
                    .get_item("repr")?
                    .ok_or_else(|| exact_error(Refusal::Source))?;
                let depth = fields
                    .get_item("_scope_depth")?
                    .ok_or_else(|| exact_error(Refusal::Source))?;
                if !original.is(slf.bind(py)) || !depth.is_exact_instance_of::<pyo3::types::PyInt>()
                {
                    rep.refuse_exact(Refusal::Source);
                    return Err(exact_error(Refusal::Source));
                }
                depth.extract::<usize>()?
            };
            let native_depth=rep.retained_label_owner(py)?.map_or(0,|o|o.depth);
            if (native_depth!=0 && native_depth!=actual) || publication_scopes != actual || actual == 0 {
                rep.refuse_exact(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
        }
        let proof = {
            let rep = slf.borrow(py);
            if rep.is_canonical || rep.source_stamp.is_none() {
                rep.refuse_exact(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
            let mut context = rep.exact_guard()?;
            context
                .charge_capture(1, 0, std::mem::size_of::<PyLabelRootProof>() + 256)
                .map_err(exact_error)?;
            let capacity = rep
                .source_capture_capacities
                .ok_or_else(|| exact_error(Refusal::Source))?;
            let reservation = (|| -> Result<(usize, usize, usize, usize), Refusal> {
                if publication_scopes == 0 {
                    return Err(Refusal::Source);
                }
                let n = rep.inner.n_vars;
                let r = rep.inner.constraints.len();
                let names = rep.inner.variables.iter().try_fold(0usize, |a, v| {
                    a.checked_add(v.name.len()).ok_or(Refusal::Budget)
                })?;
                let d = publication_scopes;
                // One export, three constructor checks and two checks per exit;
                // each check copies n native doubles and original Python names.
                // CPython/NumPy bounds: 256 per scalar array, 128 per scalar or
                // dict slot, 128+4L per Unicode string, 64+16n per list.
                // 160 result fields and 64 stat slots bound fixed containers.
                let checks = d
                    .checked_mul(2)
                    .and_then(|x| x.checked_add(3))
                    .ok_or(Refusal::Budget)?;
                let per_check = n
                    .checked_mul(512)
                    .and_then(|x| x.checked_add(4 * names + 4 * (64 + (64 + 32) * 8)))
                    .ok_or(Refusal::Budget)?;
                let python = (160usize + 64)
                    .checked_mul(128)
                    .and_then(|x| x.checked_add(n * (256 + 128 * 8) + r * 128))
                    .and_then(|x| x.checked_add(checks.checked_mul(per_check)?))
                    .ok_or(Refusal::Budget)?;
                let entries = d
                    .checked_mul(rep.source_nodes.len() + capacity[20] + n + r + 465 + 48)
                    .and_then(|x| x.checked_add(checks.checked_mul(3 * n + 1)?))
                    .ok_or(Refusal::Budget)?;
                let ops = d
                    .checked_mul(capacity[19] + 128 + 128 + 160 * 160 + 64 * 64 + 512 + 8 * n + 32 + 64 + 3 * (64 + 30) + 3 * (160 + 30) + 256 + 48 + 94 + 32)
                    .and_then(|x| x.checked_add(checks.checked_mul(8 * n + 32)?))
                    .and_then(|x| x.checked_add(160 + 64 + 8 * n + r))
                    .ok_or(Refusal::Budget)?;
                let bytes = d
                    .checked_mul(
                        capacity[18]
                            + 8192
                            + n * 256
                            + 1024
                            + (160 + 64) * 16
                            + 256
                            + 64
                            + (164 + 64) * 128
                            + 128 + 6 * 384 + 1024 + 48 * 128 + 384,
                    )
                    .and_then(|x| x.checked_add(python))
                    .ok_or(Refusal::Budget)?;
                Ok((
                    ops,
                    entries,
                    bytes,
                    d.checked_mul(capacity[20]).ok_or(Refusal::Budget)?,
                ))
            })();
            let (ops, entries, bytes, edges) = match reservation {
                Ok(v) => v,
                Err(e) => {
                    context.refuse(e);
                    return Err(exact_error(e));
                }
            };
            context
                .prepare_label_publication(ops, entries, bytes, edges)
                .map_err(exact_error)?;
            context.label_root_proof().map_err(exact_error)?
        };
        let Some(proof) = proof else {
            return Ok(None);
        };
        // No owner Mutex is held while allocating a Python object.
        let output = Py::new(
            py,
            PyLabelRootProof {
                proof,
                representation: slf.clone_ref(py),
            },
        )?;
        drop(slf.borrow(py).attached_guard()?);
        Ok(Some(output))
    }

    /// Actual retained and transient capture capacities, for private audit only.
    fn _source_capture_capacities(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.exact_guard()?
            .charge_capture(32, 0, 4096)
            .map_err(exact_error)?;
        self.export_value(py, self.source_capture_capacities)
    }

    /// Private full numeric inventory for fixed refusal controls; no optimization.
    fn _label_preflight(&self, py: Python<'_>) -> PyResult<PyObject> {
        if self.is_canonical || self.source_stamp.is_none() {
            self.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let plan = self.exact_guard()?.label_preflight().map_err(exact_error)?;
        self.exact_guard()?
            .charge_capture(32, 0, 4096)
            .map_err(exact_error)?;
        let Some(p) = plan else {
            return self.export_value(py, Option::<usize>::None);
        };
        let out = PyDict::new(py);
        out.set_item("groups", p.groups)?;
        out.set_item("states", p.states)?;
        out.set_item("max_separator", p.max_separator)?;
        out.set_item("remaining_native_operations", p.operations)?;
        out.set_item("remaining_native_entries", p.entries)?;
        out.set_item("remaining_native_explicit_bytes", p.explicit_bytes)?;
        out.set_item("local_margin_ops", 0)?;
        out.set_item("local_margin_bytes", 0)?;
        out.set_item(
            "fits_native_with_local_margin",
            p.fits_native_with_local_margin,
        )?;
        out.set_item("numeric_table_allocated", false)?;
        out.set_item("integrated_publication_qualified", false)?;
        self.exact_guard()?.poll().map_err(exact_error)?;
        Ok(out.into())
    }

    /// Private diagnostic: admitted source and fixed plan only, never a proof.
    /// Numeric label tables and public result authority are deliberately absent.
    fn _label_inventory(&self, py: Python<'_>) -> PyResult<PyObject> {
        if self.is_canonical || self.source_stamp.is_none() {
            self.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let inventory = self.exact_guard()?.label_inventory().map_err(exact_error)?;
        let Some(inventory) = inventory else {
            return self.export_value(py, Option::<usize>::None);
        };
        let slots = inventory.groups.len() * 3
            + inventory.order.len()
            + inventory.states.len()
            + inventory.separators.iter().map(Vec::len).sum::<usize>();
        // Explicit diagnostic export envelope. This is not the unimplemented
        // proof/result/NumPy/publication allocation inventory.
        self.exact_guard()?
            .charge_capture(
                slots + 1,
                0,
                slots * 64 + (inventory.groups.len() + inventory.separators.len() + 16) * 128,
            )
            .map_err(exact_error)?;
        let out = PyDict::new(py);
        out.set_item("groups", inventory.groups)?;
        out.set_item("edges", inventory.edges)?;
        out.set_item("order", inventory.order)?;
        out.set_item("separators", inventory.separators)?;
        out.set_item("states", inventory.states)?;
        out.set_item("layout_rational_term_node_form", inventory.layout)?;
        out.set_item("numeric_table_allocated", false)?;
        out.set_item("proof_authority", false)?;
        self.exact_guard()?.poll().map_err(exact_error)?;
        Ok(out.into())
    }

    /// Remaining earliest native allowance for a cooperative backend handoff.
    fn remaining_time(&self) -> PyResult<Option<f64>> {
        self.exact_guard()?.remaining_time().map_err(exact_error)
    }
    /// Fixed-size diagnostic state. Inspecting it never admits a raw model.
    /// Zero counters without owner_attached mean no attached counters, not a
    /// claim that a failed admission performed no work.
    fn exact_status(&self, py: Python<'_>) -> PyResult<PyObject> {
        let _gc = CaptureGcGuard::new(py);
        let (owner_attached, refusal, ops, entries, payload, edges) = match self.exact.get() {
            None => (false, None, 0, 0, 0, 0),
            Some(Err(reason)) => (false, Some(*reason), 0, 0, 0, 0),
            Some(Ok(shared)) => {
                let context = shared.lock().map_err(|_| exact_error(Refusal::Source))?;
                let stats = context.stats();
                (
                    true,
                    context.refusal(),
                    stats.ops,
                    stats.entries,
                    stats.payload,
                    stats.edges,
                )
            }
        };
        let out = PyDict::new(py);
        out.set_item("owner_attached", owner_attached)?;
        out.set_item("refusal", refusal.map(|r| format!("{r:?}")))?;
        out.set_item("ops", ops)?;
        out.set_item("entries", entries)?;
        out.set_item("payload", payload)?;
        out.set_item("edges", edges)?;
        out.set_item("source_nodes", self.source_nodes.len())?;
        out.set_item("source_capture", self.source_stamp.is_some())?;
        Ok(out.into())
    }
    /// Detached capture content plus original owner identities, for provenance.
    fn source_content<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let stamp = self
            .source_stamp
            .as_ref()
            .ok_or_else(|| exact_error(Refusal::Source))?;
        self.exact_guard()?
            .charge_capture(
                stamp.len() / 64 + 1,
                0,
                stamp
                    .len()
                    .checked_add(512)
                    .ok_or_else(|| exact_error(Refusal::Budget))?,
            )
            .map_err(exact_error)?;
        let out = PyBytes::new(py, stamp);
        self.exact_guard()?.poll().map_err(exact_error)?;
        Ok(out)
    }
    /// Publication-only content validation; terminal authority is not exported.
    #[pyo3(signature=(model, _label_expected=None))]
    fn source_matches<'py>(&self,py:Python<'py>,model:&Bound<'py,PyAny>,
        _label_expected:Option<&Bound<'py,PyTuple>>)->PyResult<bool>{
        self.source_matches_native(py,model,_label_expected,false)
    }

    /// Number of expression nodes in the arena.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.arena.len()
    }

    /// Total number of scalar variables.
    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    /// Number of constraints.
    #[getter]
    fn n_constraints(&self) -> usize {
        self.inner.constraints.len()
    }

    /// Number of variable blocks.
    #[getter]
    fn n_var_blocks(&self) -> usize {
        self.inner.variables.len()
    }

    /// Objective sense as string.
    #[getter]
    fn objective_sense(&self) -> PyResult<&str> {
        let _owner = self.reserve_metadata(1, Some(0))?;
        Ok(match self.inner.objective_sense {
            ObjectiveSense::Minimize => "minimize",
            ObjectiveSense::Maximize => "maximize",
        })
    }

    /// Variable names.
    fn var_names(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.inner.variables.len();
        let mut owner = self.reserve_metadata(
            n,
            n.checked_mul(std::mem::size_of::<String>() + 128)
                .and_then(|v| v.checked_add(64)),
        )?;
        let mut names = Vec::with_capacity(n);
        for v in &self.inner.variables {
            metadata_charge(&mut owner, 1, v.name.len().checked_mul(5))?;
            names.push(v.name.clone());
        }
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, names)
    }

    /// Variable types as strings.
    fn var_types(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.inner.variables.len();
        let mut owner = self.reserve_metadata(
            n,
            n.checked_mul(std::mem::size_of::<String>() + 128)
                .and_then(|v| v.checked_add(64)),
        )?;
        let mut types = Vec::with_capacity(n);
        for v in &self.inner.variables {
            let name = match v.var_type {
                VarType::Continuous => "continuous",
                VarType::Binary => "binary",
                VarType::Integer => "integer",
            };
            metadata_charge(&mut owner, 1, Some(name.len()))?;
            types.push(name.to_owned());
        }
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, types)
    }

    /// Variable shapes.
    fn var_shapes(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.inner.variables.len();
        let mut owner =
            self.reserve_metadata(n, n.checked_mul(std::mem::size_of::<Vec<usize>>()))?;
        let mut shapes = Vec::with_capacity(n);
        for v in &self.inner.variables {
            metadata_charge(
                &mut owner,
                1,
                v.shape.len().checked_mul(std::mem::size_of::<usize>()),
            )?;
            shapes.push(v.shape.clone());
        }
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, shapes)
    }

    /// Variable lower bounds (flat).
    fn var_lb(&self, py: Python<'_>, index: usize) -> PyResult<PyObject> {
        let v = self
            .inner
            .variables
            .get(index)
            .ok_or_else(|| self.reject_metadata_index())?;
        let owner = self.reserve_metadata(
            v.lb.len(),
            v.lb.len()
                .checked_mul(std::mem::size_of::<f64>() + 32)
                .and_then(|x| x.checked_add(64)),
        )?;
        let values = v.lb.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, values)
    }

    /// Variable upper bounds (flat).
    fn var_ub(&self, py: Python<'_>, index: usize) -> PyResult<PyObject> {
        let v = self
            .inner
            .variables
            .get(index)
            .ok_or_else(|| self.reject_metadata_index())?;
        let owner = self.reserve_metadata(
            v.ub.len(),
            v.ub.len()
                .checked_mul(std::mem::size_of::<f64>() + 32)
                .and_then(|x| x.checked_add(64)),
        )?;
        let values = v.ub.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, values)
    }

    /// `.nl` `x`-segment starting point as `[(column, value), ...]`, sorted by
    /// column, one entry per column.
    ///
    /// A *partial* map, deliberately: the segment names only the columns the
    /// file gave a starting value for, and a dense vector could not tell
    /// "starting value 0.0" from "no starting value". Empty for a model that
    /// did not come from a `.nl` file and for every model a transform on this
    /// class produces — those renumber columns, so inheriting the entries would
    /// mean inheriting stale indices (#1225).
    fn initial_point(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.initial_point.len();
        let owner = self.reserve_metadata(n, n.checked_mul(std::mem::size_of::<(usize, f64)>()))?;
        let values = self.initial_point.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, values)
    }

    /// `.nl` suffix segments as `[(kind, name, [(index, value), ...]), ...]`, in
    /// file order (#1921). `kind & 3` is the entity (0 variable, 1 constraint,
    /// 2 objective, 3 problem) and `kind & 4` marks real values. Empty for a
    /// model that did not come from a `.nl` file and for every transformed repr.
    fn suffixes(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.suffixes.len();
        let mut owner =
            self.reserve_metadata(n, n.checked_mul(std::mem::size_of::<NlSuffixEntry>()))?;
        for (_, name, entries) in &self.suffixes {
            metadata_charge(
                &mut owner,
                entries.len(),
                entries
                    .len()
                    .checked_mul(std::mem::size_of::<(usize, f64)>())
                    .and_then(|n| n.checked_add(name.len())),
            )?;
        }
        let values = self.suffixes.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, values)
    }

    /// Tighten variable block `block_idx`'s element-wise bounds by
    /// intersection with the supplied `lb`/`ub` vectors. Element `k`
    /// of the stored block satisfies
    ///     `new_lb[k] = max(stored_lb[k], lb[k])`
    ///     `new_ub[k] = min(stored_ub[k], ub[k])`.
    /// Returns the number of endpoint updates that strictly tightened.
    /// Used by the A3 Rust↔Python presolve handshake.
    fn tighten_var_bounds(
        &mut self,
        block_idx: usize,
        lb: &Bound<'_, PyAny>,
        ub: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let width = {
            let mut context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            let Some(v) = context.source().variables.get(block_idx) else {
                context.refuse(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            };
            v.size
        };
        self.check_proof_width(lb, width)?;
        self.check_proof_width(ub, width)?;
        let lb = self.read_proof_vector(lb, width, false)?;
        let ub = self.read_proof_vector(ub, width, false)?;
        if block_idx >= self.inner.variables.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "block_idx {} out of range (n_blocks = {})",
                block_idx,
                self.inner.variables.len()
            )));
        }
        let v = &mut self.inner.variables[block_idx];
        if lb.len() != v.lb.len() || ub.len() != v.ub.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "bound length mismatch: block has {} elements, got lb={} ub={}",
                v.lb.len(),
                lb.len(),
                ub.len()
            )));
        }
        let mut count: usize = 0;
        for i in 0..v.lb.len() {
            if lb[i] > v.lb[i] + 1e-12 {
                v.lb[i] = lb[i];
                count += 1;
            }
            if ub[i] < v.ub[i] - 1e-12 {
                v.ub[i] = ub[i];
                count += 1;
            }
        }
        self.exact_guard()?.poll().map_err(exact_error)?;
        Ok(count)
    }

    fn is_objective_linear(&self) -> PyResult<bool> {
        Ok(self
            .affine_form(self.affine_source_root(None)?.0)?
            .is_some())
    }
    fn is_objective_quadratic(&self) -> PyResult<bool> {
        self.is_objective_linear()
    }
    fn is_objective_bilinear(&self) -> bool {
        false
    }

    /// Compatibility layout containing only source-proved exact affine data.
    /// Quadratic structure is suspended; proof refusal propagates as an error.
    #[pyo3(signature = (max_terms = 20_000_000))]
    #[allow(clippy::type_complexity)]
    fn objective_quadratic_form(&self, py: Python<'_>, max_terms: usize) -> PyResult<PyObject> {
        let root = self.affine_source_root(None)?;
        let Some((constant, terms)) = self.affine_form(root.0)? else {
            return self.export_value(py, py.None());
        };
        if terms.len() > max_terms {
            self.exact_guard()?.refuse(Refusal::Budget);
            return Err(exact_error(Refusal::Budget));
        }
        self.exact_guard()?
            .charge_capture(
                terms.len(),
                0,
                terms.len() * std::mem::size_of::<(usize, f64)>(),
            )
            .map_err(exact_error)?;
        let (indices, values): (Vec<usize>, Vec<f64>) = terms.into_iter().unzip();
        self.export_value(
            py,
            Some((
                Vec::<usize>::new(),
                Vec::<usize>::new(),
                Vec::<f64>::new(),
                indices,
                values,
                constant,
            )),
        )
    }
    #[pyo3(signature = (i, max_terms = 20_000_000))]
    #[allow(clippy::type_complexity)]
    fn constraint_quadratic_form(
        &self,
        py: Python<'_>,
        i: usize,
        max_terms: usize,
    ) -> PyResult<PyObject> {
        let root = self.affine_source_root(Some(i))?;
        let Some((constant, terms)) = self.affine_form(root.0)? else {
            return self.export_value(py, py.None());
        };
        if terms.len() > max_terms {
            self.exact_guard()?.refuse(Refusal::Budget);
            return Err(exact_error(Refusal::Budget));
        }
        self.exact_guard()?
            .charge_capture(
                terms.len(),
                0,
                terms.len() * std::mem::size_of::<(usize, f64)>(),
            )
            .map_err(exact_error)?;
        let (indices, values): (Vec<usize>, Vec<f64>) = terms.into_iter().unzip();
        self.export_value(
            py,
            Some((
                Vec::<usize>::new(),
                Vec::<usize>::new(),
                Vec::<f64>::new(),
                indices,
                values,
                constant,
            )),
        )
    }

    fn is_constraint_linear(&self, i: usize) -> PyResult<bool> {
        Ok(self
            .affine_form(self.affine_source_root(Some(i))?.0)?
            .is_some())
    }
    fn is_constraint_quadratic(&self, i: usize) -> PyResult<bool> {
        self.is_constraint_linear(i)
    }

    /// Constraint name (or None).
    fn constraint_name(&self, py: Python<'_>, i: usize) -> PyResult<PyObject> {
        let row = self
            .inner
            .constraints
            .get(i)
            .ok_or_else(|| self.reject_metadata_index())?;
        let owner = self.reserve_metadata(1, Some(row.name.as_ref().map_or(0, String::len)))?;
        let name = row.name.clone();
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, name)
    }

    /// Constraint sense as string ("<=", "==", or ">=").
    fn constraint_sense(&self, i: usize) -> PyResult<&str> {
        let c = self
            .inner
            .constraints
            .get(i)
            .ok_or_else(|| self.reject_metadata_index())?;
        let _owner = self.reserve_metadata(1, Some(0))?;
        Ok(match c.sense {
            ConstraintSense::Le => "<=",
            ConstraintSense::Eq => "==",
            ConstraintSense::Ge => ">=",
        })
    }

    /// Constraint right-hand side.
    fn constraint_rhs(&self, i: usize) -> PyResult<f64> {
        let c = self
            .inner
            .constraints
            .get(i)
            .ok_or_else(|| self.reject_metadata_index())?;
        let _owner = self.reserve_metadata(1, Some(0))?;
        Ok(c.rhs)
    }

    /// Number of nodes in the expression arena (alias for arena access).
    fn arena_len(&self) -> usize {
        self.inner.arena.len()
    }

    /// Return a Python dict describing arena node at `idx`.
    fn get_node(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let _gc = CaptureGcGuard::new(py);
        if idx >= self.inner.arena.len() {
            drop(self.attached_guard()?);
            let _ = self.reject_metadata_index();
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "node index {idx} out of range (arena has {} nodes)",
                self.inner.arena.len()
            )));
        }
        let node = self.inner.arena.get(ExprId(idx));
        let mut owner = self.reserve_metadata(1, Some(256))?;
        match node {
            ExprNode::ConstantArray(data, shape) => {
                metadata_charge(
                    &mut owner,
                    data.len(),
                    data.len().checked_mul(std::mem::size_of::<f64>()),
                )?;
                metadata_charge(
                    &mut owner,
                    shape.len(),
                    shape.len().checked_mul(std::mem::size_of::<usize>()),
                )?;
            }
            ExprNode::Variable { name, shape, .. } => {
                metadata_charge(
                    &mut owner,
                    shape.len() + 1,
                    shape
                        .len()
                        .checked_mul(std::mem::size_of::<usize>())
                        .and_then(|n| n.checked_add(name.len())),
                )?;
            }
            ExprNode::Parameter { name, value, shape } => {
                metadata_charge(
                    &mut owner,
                    value.len() + 1,
                    value
                        .len()
                        .checked_mul(std::mem::size_of::<f64>())
                        .and_then(|n| n.checked_add(name.len())),
                )?;
                metadata_charge(
                    &mut owner,
                    shape.len(),
                    shape.len().checked_mul(std::mem::size_of::<usize>()),
                )?;
            }
            ExprNode::FunctionCall { args, .. } => metadata_charge(
                &mut owner,
                args.len(),
                args.len().checked_mul(std::mem::size_of::<usize>()),
            )?,
            ExprNode::SumOver { terms } => metadata_charge(
                &mut owner,
                terms.len(),
                terms.len().checked_mul(std::mem::size_of::<usize>()),
            )?,
            ExprNode::Index { index, .. } => match index {
                IndexSpec::Scalar(_) => {}
                IndexSpec::Tuple(indices) => metadata_charge(
                    &mut owner,
                    indices.len(),
                    indices.len().checked_mul(std::mem::size_of::<usize>()),
                )?,
                IndexSpec::Multi(elements) => {
                    metadata_charge(&mut owner, elements.len(), elements.len().checked_mul(128))?
                }
            },
            _ => {}
        }
        let dict = PyDict::new(py);
        match node {
            ExprNode::Constant(v) => {
                dict.set_item("type", "constant")?;
                dict.set_item("value", *v)?;
            }
            ExprNode::ConstantArray(data, shape) => {
                dict.set_item("type", "constant_array")?;
                dict.set_item("value", data.clone())?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::Variable {
                name,
                index,
                size,
                shape,
            } => {
                dict.set_item("type", "variable")?;
                dict.set_item("name", name.clone())?;
                dict.set_item("index", *index)?;
                dict.set_item("size", *size)?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::Parameter { name, value, shape } => {
                dict.set_item("type", "parameter")?;
                dict.set_item("name", name.clone())?;
                dict.set_item("value", value.clone())?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::BinaryOp { op, left, right } => {
                dict.set_item("type", "binary_op")?;
                dict.set_item(
                    "op",
                    match op {
                        BinOp::Add => "+",
                        BinOp::Sub => "-",
                        BinOp::Mul => "*",
                        BinOp::Div => "/",
                        BinOp::Pow => "**",
                    },
                )?;
                dict.set_item("left", left.0)?;
                dict.set_item("right", right.0)?;
            }
            ExprNode::UnaryOp { op, operand } => {
                dict.set_item("type", "unary_op")?;
                dict.set_item(
                    "op",
                    match op {
                        UnOp::Neg => "neg",
                        UnOp::Abs => "abs",
                    },
                )?;
                dict.set_item("arg", operand.0)?;
            }
            ExprNode::FunctionCall { func, args } => {
                dict.set_item("type", "function_call")?;
                let func_name: String = if let MathFunc::NormP(p) = func {
                    format!("norm{p}")
                } else {
                    match func {
                        MathFunc::Exp => "exp",
                        MathFunc::Log => "log",
                        MathFunc::Log2 => "log2",
                        MathFunc::Log10 => "log10",
                        MathFunc::Sqrt => "sqrt",
                        MathFunc::Sin => "sin",
                        MathFunc::Cos => "cos",
                        MathFunc::Tan => "tan",
                        MathFunc::Atan => "atan",
                        MathFunc::Sinh => "sinh",
                        MathFunc::Cosh => "cosh",
                        MathFunc::Asin => "asin",
                        MathFunc::Acos => "acos",
                        MathFunc::Tanh => "tanh",
                        MathFunc::Abs => "abs",
                        MathFunc::Sign => "sign",
                        MathFunc::Min => "min",
                        MathFunc::Max => "max",
                        MathFunc::Prod => "prod",
                        MathFunc::Norm2 => "norm2",
                        MathFunc::Asinh => "asinh",
                        MathFunc::Acosh => "acosh",
                        MathFunc::Atanh => "atanh",
                        MathFunc::Erf => "erf",
                        MathFunc::Log1p => "log1p",
                        MathFunc::Sigmoid => "sigmoid",
                        MathFunc::Softplus => "softplus",
                        MathFunc::Entropy => "entropy",
                        MathFunc::Centropy => "centropy",
                        MathFunc::Norm1 => "norm1",
                        MathFunc::NormInf => "norminf",
                        MathFunc::NormP(_) => unreachable!(),
                    }
                    .to_string()
                };
                dict.set_item("func", func_name)?;
                let mut arg_indices = Vec::with_capacity(args.len());
                for arg in args {
                    poll_metadata(&owner)?;
                    arg_indices.push(arg.0);
                }
                dict.set_item("args", arg_indices)?;
            }
            ExprNode::Index { base, index } => {
                dict.set_item("type", "index")?;
                dict.set_item("base", base.0)?;
                match index {
                    IndexSpec::Scalar(i) => dict.set_item("index_spec", *i)?,
                    IndexSpec::Tuple(indices) => dict.set_item("index_spec", indices.clone())?,
                    IndexSpec::Multi(elems) => {
                        // Encode each axis as either an int (scalar) or a
                        // string slice spec like ":" / "1:3" / "::2".
                        let parts = pyo3::types::PyList::empty(py);
                        for e in elems {
                            poll_metadata(&owner)?;
                            match e {
                                IndexElem::Scalar(i) => parts.append(*i)?,
                                IndexElem::Slice { start, stop, step } => {
                                    parts.append(format_slice(*start, *stop, *step))?
                                }
                                IndexElem::NewAxis => parts.append(py.None())?,
                                IndexElem::Ellipsis => parts.append(py.Ellipsis())?,
                            }
                        }
                        dict.set_item("index_spec", parts)?;
                    }
                }
            }
            ExprNode::MatMul { left, right } => {
                dict.set_item("type", "matmul")?;
                dict.set_item("left", left.0)?;
                dict.set_item("right", right.0)?;
            }
            ExprNode::Sum { operand, axis } => {
                dict.set_item("type", "sum")?;
                dict.set_item("operand", operand.0)?;
                dict.set_item("axis", *axis)?;
            }
            ExprNode::SumOver { terms } => {
                dict.set_item("type", "sum_over")?;
                let mut term_indices = Vec::with_capacity(terms.len());
                for term in terms {
                    poll_metadata(&owner)?;
                    term_indices.push(term.0);
                }
                dict.set_item("terms", term_indices)?;
            }
        }
        poll_metadata(&owner)?;
        Ok(dict.into())
    }

    /// ExprId (index) of the objective expression root.
    fn objective_id(&self) -> usize {
        self.inner.objective.0
    }

    /// Flat "tape program" for the whole arena, in one call.
    ///
    /// Lowering the arena to POUNCE's AD tape was measured at 93-94% of the tape
    /// build, and that cost is the *reading*, not POUNCE: `get_node` materializes
    /// a Python dict per node, so a 12 000-row model pays ~470 000 dict
    /// round-trips. This returns the same information as parallel arrays instead,
    /// so the caller indexes numpy rather than allocating a dict per node.
    ///
    /// POUNCE ships as a Python extension and is not a Rust dependency here, so
    /// the tape nodes themselves must still be constructed on the Python side;
    /// what moves into Rust is the arena walk and the variable-slot arithmetic.
    ///
    /// Returns `(op, a, b, k, args_flat, args_ptr)`:
    ///   * `op[i]`   opcode for node `i` (see the OP_* constants below)
    ///   * `a[i]`,`b[i]`  operand node ids, or -1 when unused
    ///   * `k[i]`    literal payload: the value for CONST, the **flat variable
    ///               slot** for VAR (already offset-resolved here, so the caller
    ///               never redoes block arithmetic and cannot alias a variable)
    ///   * `args_flat[args_ptr[i]..args_ptr[i+1]]`  operands of n-ary nodes
    ///
    /// Nodes this encoding does not cover (constant arrays, matmul, axis sums,
    /// non-integer indexing) are emitted as `OP_UNSUPPORTED` rather than skipped,
    /// so a caller that roots a row at one fails loudly instead of building a
    /// DIFFERENT tape than the Python path.
    ///
    /// Opcodes: 0 unsupported, 1 const, 2 var, 3 add, 4 sub, 5 mul, 6 div,
    /// 7 pow, 8 neg, 9 abs, 10 sumover, 20+ MathFunc in declaration order.
    #[allow(clippy::type_complexity)]
    fn tape_program<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        if !self.is_canonical {
            self.exact_guard()?.refuse(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:canonical_repr required for numerical lowering",
            ));
        }
        let mut context = self.exact_guard()?;
        context.poll().map_err(exact_error)?;
        let n = self.inner.arena.len();
        let mut argument_count = 0usize;
        for i in 0..n {
            context.charge_capture(1, 0, 0).map_err(exact_error)?;
            if let ExprNode::SumOver { terms } = self.inner.arena.get(ExprId(i)) {
                let Some(next) = argument_count.checked_add(terms.len()) else {
                    context.refuse(Refusal::Budget);
                    return Err(exact_error(Refusal::Budget));
                };
                argument_count = next;
            }
        }
        let Some(payload) = n
            .checked_mul(44)
            .and_then(|v| argument_count.checked_mul(8).and_then(|a| v.checked_add(a)))
            .and_then(|v| {
                self.inner
                    .variables
                    .len()
                    .checked_mul(8)
                    .and_then(|a| v.checked_add(a))
            })
            .and_then(|v| v.checked_add(8 + 6 * 128))
        else {
            context.refuse(Refusal::Budget);
            return Err(exact_error(Refusal::Budget));
        };
        context
            .charge_capture(n + self.inner.variables.len() + argument_count, 0, payload)
            .map_err(exact_error)?;
        use numpy::PyArray1;

        const OP_UNSUPPORTED: i32 = 0;
        const OP_CONST: i32 = 1;
        const OP_VAR: i32 = 2;
        const OP_SUMOVER: i32 = 10;
        const OP_FUNC_BASE: i32 = 20;

        // Flat offset of each variable block, matching `ExprArena::add_variable`
        // (`offset = n_vars`, advanced by the block size).
        let mut offsets: Vec<usize> = Vec::with_capacity(self.inner.variables.len());
        let mut run = 0usize;
        for v in &self.inner.variables {
            context.poll().map_err(exact_error)?;
            offsets.push(v.offset.max(run.min(v.offset)));
            run = v.offset + v.size;
        }

        let mut op = vec![OP_UNSUPPORTED; n];
        let mut a = vec![-1i64; n];
        let mut b = vec![-1i64; n];
        let mut k = vec![0.0f64; n];
        let mut args_flat: Vec<i64> = Vec::with_capacity(argument_count);
        let mut args_ptr: Vec<i64> = Vec::with_capacity(n + 1);
        // Which variable block a node denotes, so an Index above it resolves.
        let mut block_of: Vec<i64> = vec![-1; n];

        for i in 0..n {
            context.poll().map_err(exact_error)?;
            args_ptr.push(args_flat.len() as i64);
            match self.inner.arena.get(ExprId(i)) {
                ExprNode::Constant(v) => {
                    op[i] = OP_CONST;
                    k[i] = *v;
                }
                ExprNode::Parameter { value, .. } if value.len() == 1 => {
                    op[i] = OP_CONST;
                    k[i] = value[0];
                }
                ExprNode::Variable { index, size, .. } => {
                    block_of[i] = *index as i64;
                    if *size == 1 {
                        op[i] = OP_VAR;
                        k[i] = offsets[*index] as f64;
                    }
                }
                ExprNode::Index { base, index } => {
                    let blk = block_of[base.0];
                    if blk >= 0 {
                        let vi = &self.inner.variables[blk as usize];
                        if let Some(flat) = flat_slot(&vi.shape, index) {
                            if flat < vi.size {
                                op[i] = OP_VAR;
                                k[i] = (vi.offset + flat) as f64;
                            }
                        }
                    }
                }
                ExprNode::BinaryOp { op: o, left, right } => {
                    op[i] = match o {
                        BinOp::Add => 3,
                        BinOp::Sub => 4,
                        BinOp::Mul => 5,
                        BinOp::Div => 6,
                        BinOp::Pow => 7,
                    };
                    a[i] = left.0 as i64;
                    b[i] = right.0 as i64;
                }
                ExprNode::UnaryOp { op: o, operand } => {
                    op[i] = match o {
                        UnOp::Neg => 8,
                        UnOp::Abs => 9,
                    };
                    a[i] = operand.0 as i64;
                }
                ExprNode::FunctionCall { func, args } if args.len() == 1 => {
                    op[i] = OP_FUNC_BASE + math_func_code(*func);
                    a[i] = args[0].0 as i64;
                }
                ExprNode::SumOver { terms } => {
                    op[i] = OP_SUMOVER;
                    for (j, t) in terms.iter().enumerate() {
                        if j % 256 == 0 {
                            context.poll().map_err(exact_error)?;
                        }
                        args_flat.push(t.0 as i64);
                    }
                }
                _ => {}
            }
        }
        args_ptr.push(args_flat.len() as i64);

        context.poll().map_err(exact_error)?;
        drop(context);
        let output = (
            PyArray1::from_vec(py, op),
            PyArray1::from_vec(py, a),
            PyArray1::from_vec(py, b),
            PyArray1::from_vec(py, k),
            PyArray1::from_vec(py, args_flat),
            PyArray1::from_vec(py, args_ptr),
        );
        self.exact_guard()?.poll().map_err(exact_error)?;
        self.export_value(py, output)
    }

    /// Array expansion is outside admitted scalar source capture. This
    /// diagnostic export is suspended rather than given a fresh allowance.
    #[allow(clippy::type_complexity)]
    fn tape_program_expanded<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray1<i32>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        i64,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
    )> {
        let _ = py;
        self.refuse_exact(Refusal::Source);
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "exact-affine:SourceRefusal:expanded array tape export is suspended",
        ))
    }

    /// NL coefficient partition/export is suspended pending source qualification.
    #[pyo3(signature = (model_name, initial_point=None))]
    fn write_nl(
        &self,
        model_name: &Bound<'_, PyAny>,
        initial_point: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let _ = (model_name, initial_point);
        self.exact_guard()?.refuse(Refusal::Source);
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "exact-affine:suspended:nl coefficient export",
        ))
    }

    /// The row-mapped NL export route has the same explicit suspension.
    #[pyo3(signature = (model_name, initial_point=None))]
    fn write_nl_with_row_order(
        &self,
        model_name: &Bound<'_, PyAny>,
        initial_point: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(String, Vec<usize>)> {
        let _ = (model_name, initial_point);
        self.exact_guard()?.refuse(Refusal::Source);
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "exact-affine:suspended:nl coefficient export",
        ))
    }

    /// How many leading constraints came from the Rust model builder.
    ///
    /// Exposed so a test can assert the boundary the `.nl` writer reorders on,
    /// rather than inferring it from row names.
    #[getter]
    fn n_builder_constraints(&self) -> usize {
        self.n_builder_constraints
    }

    /// ExprId (index) of each constraint expression root.
    fn constraint_ids(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.inner.constraints.len();
        let owner = self.reserve_metadata(n, n.checked_mul(std::mem::size_of::<usize>()))?;
        let mut roots = Vec::with_capacity(n);
        for c in &self.inner.constraints {
            poll_metadata(&owner)?;
            roots.push(c.body.0);
        }
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, roots)
    }

    /// (expr_id, sense, rhs) for constraint i.
    fn constraint_info(&self, py: Python<'_>, i: usize) -> PyResult<PyObject> {
        let c = self
            .inner
            .constraints
            .get(i)
            .ok_or_else(|| self.reject_metadata_index())?;
        let owner =
            self.reserve_metadata(1, Some(std::mem::size_of::<(usize, String, f64)>() + 2))?;
        let sense = match c.sense {
            ConstraintSense::Le => "<=",
            ConstraintSense::Eq => "==",
            ConstraintSense::Ge => ">=",
        };
        let result = (c.body.0, sense.to_owned(), c.rhs);
        poll_metadata(&owner)?;
        drop(owner);
        self.export_value(py, result)
    }

    /// Number of complementarity relations recovered from a `.nl` file (#658).
    /// Zero for models built any other way.
    #[getter]
    fn n_complementarities(&self) -> usize {
        self.complementarities.len()
    }

    /// (body_expr_id, complementary_var_index, flag) for complementarity `i`.
    ///
    /// `body_expr_id` indexes the expression arena (walk it with `get_node`);
    /// `complementary_var_index` is the 0-based variable the body is
    /// complementary to; `flag` is the raw AMPL MP `ComplInfo` bound flag
    /// (bit 0 ⇒ body lower bound `-inf`, bit 1 ⇒ body upper bound `+inf`).
    fn complementarity_info(&self, i: usize) -> PyResult<(usize, usize, usize)> {
        let c = self.complementarities.get(i).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "complementarity index {i} out of range (have {})",
                self.complementarities.len()
            ))
        })?;
        Ok((c.body.0, c.var_index, c.flag))
    }

    /// Evaluate the objective at a given point x.
    ///
    /// Accepts non-contiguous input (e.g. a strided/sliced or transposed numpy
    /// view): the values are materialized into a contiguous buffer rather than
    /// requiring a zero-copy slice. `as_slice()` returns `None` for a
    /// non-contiguous array, and unwrapping it panicked across the FFI boundary
    /// (Rust-2); collecting the elements evaluates the point instead.
    fn evaluate_objective(&self, x: numpy::PyReadonlyArray1<f64>) -> PyResult<f64> {
        let model = self.numerical_model()?;
        if x.len() != model.n_vars {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "numerical point width differs from model",
            ));
        }
        let x_vec: Vec<f64> = x.as_array().iter().copied().collect();
        Ok(model.evaluate_objective(&x_vec))
    }

    /// Evaluate constraint body at a given point x.
    ///
    /// Accepts non-contiguous input by materializing a contiguous buffer (see
    /// [`Self::evaluate_objective`]); Rust-2.
    fn evaluate_constraint(&self, i: usize, x: numpy::PyReadonlyArray1<f64>) -> PyResult<f64> {
        let model = self.numerical_model()?;
        if x.len() != model.n_vars {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "numerical point width differs from model",
            ));
        }
        let x_vec: Vec<f64> = x.as_array().iter().copied().collect();
        let row = model.constraints.get(i).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err("constraint index out of range")
        })?;
        Ok(model.evaluate_expr(row.body, &x_vec))
    }

    /// Project admitted exact affine rows under the shared operation allowance.
    /// Nonlinear rows are skipped. Unavailable finite-domain arithmetic raises a
    /// typed inference refusal; a source-row contradiction is reported separately
    /// from an already-empty incoming domain. Returns private bounds arrays.
    #[pyo3(signature = (max_iter, tol, time_limit_ms=None))]
    fn fbbt(
        &self,
        py: Python<'_>,
        max_iter: usize,
        tol: f64,
        time_limit_ms: Option<u64>,
    ) -> PyResult<PyObject> {
        let _ = tol;
        let deadline = exact_deadline_ms(time_limit_ms)?;
        self.exact_guard_until(deadline)?
            .reserve_intervals(self.inner.n_vars, 2)
            .map_err(exact_error)?;
        let initial = self
            .inner
            .variables
            .iter()
            .map(|v| discopt_core::presolve::fbbt::Interval::new(v.lb[0], v.ub[0]))
            .collect();
        let (bounds, contradictions, refusals, domain_empty) =
            self.project_exact(initial, max_iter, deadline)?;
        if domain_empty {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:DomainContradiction:empty supplied domain",
            ));
        }
        if let Some((row, reason)) = refusals.first() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "exact-affine:InferenceRefusal:{row}:{reason}"
            )));
        }
        if let Some(row) = contradictions.first() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "exact-affine:SourceRowContradiction:{row}"
            )));
        }
        let lbs: Vec<_> = bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<_> = bounds.iter().map(|b| b.hi).collect();
        self.export_value(
            py,
            (
                numpy::PyArray1::from_vec(py, lbs).into_any().unbind(),
                numpy::PyArray1::from_vec(py, ubs).into_any().unbind(),
            ),
        )
    }

    /// Curtis-Reid equilibration diagnostics for the linear part of the
    /// model, without running the presolve orchestrator.
    ///
    /// Returns a dict with `linear_rows_sampled`, `worst_row_dynamic_range`,
    /// `worst_col_dynamic_range`, `worst_row_index`, `worst_col_index`,
    /// `worst_row_name`, `worst_col_name`. The two ranges are the
    /// single-number "is this model badly scaled?" answer; the indices and
    /// names say which row and column attain them.
    ///
    /// The names are resolved here rather than by the caller because the
    /// indices are positions in *this* `ModelRepr`, and a Python `Model`'s
    /// constraint list does not index the same way once blocks are
    /// flattened -- handing back a raw index would invite a caller to name
    /// the wrong row.
    ///
    /// `ScalingPass` has computed these since it was written, but the pass
    /// is off by default and its delta had nowhere to go, so no caller ever
    /// saw them. This accessor is the cheap read-only route for the
    /// once-per-solve model-health check, which wants the numbers and not
    /// the scale factors.
    ///
    /// `rows_over_budget` (#1686) counts rows whose polynomial expansion
    /// exceeded `compute_equilibration`'s operation-count budget and were
    /// skipped like non-polynomial rows; the ranges cover the others.
    fn scaling_diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.require_raw_diagnostic("scaling_diagnostics")?;
        let _gc = CaptureGcGuard::new(py);
        use discopt_core::presolve::scaling::compute_equilibration;
        let (_factors, stats) = compute_equilibration(&self.inner);
        let row_name = stats
            .worst_row_index
            .and_then(|i| self.inner.constraints.get(i))
            .and_then(|c| c.name.as_ref());
        let col_name = stats
            .worst_col_index
            .and_then(|j| self.inner.variables.get(j))
            .map(|v| &v.name);
        let owner = self.reserve_metadata(
            3,
            row_name
                .map_or(0, String::len)
                .checked_add(col_name.map_or(0, String::len))
                .and_then(|n| n.checked_add(256)),
        )?;
        let dict = PyDict::new(py);
        dict.set_item("linear_rows_sampled", stats.linear_rows_sampled)?;
        dict.set_item("worst_row_dynamic_range", stats.worst_row_dynamic_range)?;
        dict.set_item("worst_col_dynamic_range", stats.worst_col_dynamic_range)?;
        dict.set_item("worst_row_index", stats.worst_row_index)?;
        dict.set_item("worst_col_index", stats.worst_col_index)?;
        // #1686: rows the deterministic expansion budget declined to examine.
        dict.set_item("rows_over_budget", stats.rows_over_budget)?;
        dict.set_item("worst_row_name", row_name.cloned())?;
        dict.set_item("worst_col_name", col_name.cloned())?;
        poll_metadata(&owner)?;
        Ok(dict.into())
    }

    /// Eliminate continuous scalar variables uniquely determined by a
    /// singleton equality constraint (M10 of #51).
    ///
    /// Returns a new `PyModelRepr` plus a stats dict with keys
    /// `variables_fixed`, `constraints_removed`, `candidates_examined`.
    fn eliminate_variables(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new(py);
        dict.set_item("variables_fixed", 0)?;
        dict.set_item("constraints_removed", 0)?;
        dict.set_item("candidates_examined", 0)?;
        dict.set_item("suspended", "exact-affine:elimination")?;
        self.export_value(
            py,
            (self.shared_view(py, self.clone_model(&self.inner)?)?, dict),
        )
    }

    /// Reformulate polynomial monomials of degree > 2 into bilinear
    /// auxiliary products (M4 of #51), and derive McCormick-style aux
    /// variable bounds from forward-interval propagation (M5).
    ///
    /// Returns a new `PyModelRepr` plus a stats dict with keys
    /// `constraints_rewritten`, `constraints_skipped`,
    /// `aux_variables_introduced`, `aux_constraints_introduced`,
    /// `aux_bounds_derived`.
    fn reformulate_polynomial(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new(py);
        for key in [
            "constraints_rewritten",
            "constraints_skipped",
            "aux_variables_introduced",
            "aux_constraints_introduced",
            "aux_bounds_derived",
        ] {
            dict.set_item(key, 0)?;
        }
        dict.set_item("suspended", "exact-affine:polynomial reformulation")?;
        self.export_value(
            py,
            (self.shared_view(py, self.clone_model(&self.inner)?)?, dict),
        )
    }

    /// Exact affine projection compatibility API. Incumbent cutoff propagation
    /// is suspended; only original source rows can produce these private bounds.
    #[pyo3(signature = (max_iter, tol, incumbent_bound=None, time_limit_ms=None))]
    fn fbbt_with_cutoff(
        &self,
        py: Python<'_>,
        max_iter: usize,
        tol: f64,
        incumbent_bound: Option<f64>,
        time_limit_ms: Option<u64>,
    ) -> PyResult<PyObject> {
        // Cutoff propagation is suspended until its independent proof contract is qualified.
        let _ = incumbent_bound;
        self.fbbt(py, max_iter, tol, time_limit_ms)
    }

    /// Classify AMP nonlinear product terms using the Rust expression arena.
    fn classify_nonlinear_terms(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.require_raw_diagnostic("classify_nonlinear_terms")?;
        let _gc = CaptureGcGuard::new(py);
        let terms = discopt_core::term_classifier::classify_nonlinear_terms(&self.inner);
        let mut owner = self.reserve_metadata(1, Some(256))?;
        for term_ids in terms.term_incidence.values() {
            metadata_charge(
                &mut owner,
                term_ids.len(),
                term_ids.len().checked_mul(std::mem::size_of::<usize>()),
            )?;
        }
        let dict = PyDict::new(py);

        dict.set_item("bilinear", terms.bilinear)?;
        dict.set_item("trilinear", terms.trilinear)?;
        dict.set_item("multilinear", terms.multilinear)?;
        dict.set_item("monomial", terms.monomial)?;
        dict.set_item("general_nl_count", terms.general_nl_count)?;
        dict.set_item("partition_candidates", terms.partition_candidates)?;

        let incidence = PyDict::new(py);
        for (var_idx, term_ids) in terms.term_incidence {
            let ids: Vec<usize> = term_ids.into_iter().collect();
            incidence.set_item(var_idx, ids)?;
        }
        dict.set_item("term_incidence", incidence)?;

        poll_metadata(&owner)?;
        Ok(dict.into())
    }

    /// Detect candidate variable permutation orbits (item D4 of issue #51).
    ///
    /// Returns a list of dicts, each `{"vars": [int, ...]}` listing
    /// variable-block indices that are exchangeable under the model's
    /// constraint and objective structure. Sound for fully-linear
    /// models; reported as candidates for nonlinear models.
    ///
    /// Returns an empty list if the objective or any constraint is
    /// not expressible as a polynomial (the kernel abstains rather
    /// than risk an unsound orbit emission).
    fn detect_symmetries(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.require_raw_diagnostic("detect_symmetries")?;
        let _gc = CaptureGcGuard::new(py);
        use discopt_core::presolve::detect_symmetries;
        let (orbits, stats) = detect_symmetries(&self.inner);
        let mut owner = self.reserve_metadata(orbits.len() + 1, Some(256))?;
        for orbit in &orbits {
            metadata_charge(
                &mut owner,
                orbit.vars.len(),
                orbit.vars.len().checked_mul(std::mem::size_of::<usize>()),
            )?;
        }
        let result = PyDict::new(py);
        let orbit_list = pyo3::types::PyList::empty(py);
        for orb in &orbits {
            let d = PyDict::new(py);
            d.set_item("vars", orb.vars.clone())?;
            orbit_list.append(d)?;
        }
        result.set_item("orbits", orbit_list)?;
        result.set_item("variables_examined", stats.variables_examined)?;
        result.set_item("orbits_found", stats.orbits_found)?;
        result.set_item("total_orbit_members", stats.total_orbit_members)?;
        poll_metadata(&owner)?;
        Ok(result.into_any().unbind())
    }

    /// Project exact affine source rows on an explicitly supplied private node
    /// box. Nonempty input intervals must be contained in the original source
    /// domain; NaN refuses. An already-empty input domain is typed independently
    /// of source-row contradictions. Every returned consequence retains the
    /// input-domain bytes and scope. Probing, cutoffs and array expansion remain
    /// suspended. This method never stores child bounds in the shared owner.
    #[pyo3(signature = (
        node_lb,
        node_ub,
        node_depth=0,
        depth_stride=4,
        max_iter=8,
        tol=1e-6,
        incumbent=None,
        probing=false,
        probe_max_vars=32,
        expand_array_rows=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn in_tree_presolve(
        &self,
        py: Python<'_>,
        node_lb: &Bound<'_, PyAny>,
        node_ub: &Bound<'_, PyAny>,
        node_depth: usize,
        depth_stride: u32,
        max_iter: usize,
        tol: f64,
        incumbent: Option<f64>,
        probing: bool,
        probe_max_vars: usize,
        expand_array_rows: Option<bool>,
    ) -> PyResult<PyObject> {
        let _ = (tol, incumbent, probing, probe_max_vars, expand_array_rows);
        let width = {
            let context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            context.source().n_vars
        };
        self.check_proof_width(node_lb, width)?;
        self.check_proof_width(node_ub, width)?;
        let node_lb = self.read_proof_vector(node_lb, width, false)?;
        let node_ub = self.read_proof_vector(node_ub, width, false)?;
        if node_lb.len() != self.inner.n_vars || node_ub.len() != self.inner.n_vars {
            return Err(exact_error(Refusal::Source));
        }
        {
            let mut context = self.exact_guard()?;
            let mut invalid = false;
            // A node domain is an explicitly supplied private descendant of
            // the captured source box. It is never stored in the shared owner.
            for (j, v) in context.source().variables.iter().enumerate() {
                context.poll().map_err(exact_error)?;
                if node_lb[j].is_nan()
                    || node_ub[j].is_nan()
                    || (node_lb[j] <= node_ub[j] && (node_lb[j] < v.lb[0] || node_ub[j] > v.ub[0]))
                {
                    invalid = true;
                    break;
                }
            }
            if invalid {
                context.refuse(Refusal::Source);
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "exact-affine:DomainRefusal:node box is not a source descendant",
                ));
            }
        }
        {
            let mut context = self.exact_guard()?;
            context
                .reserve_intervals(self.inner.n_vars, 3)
                .map_err(exact_error)?;
            context
                .charge_capture(self.inner.n_vars * 2, 0, self.inner.n_vars * 64 + 4096)
                .map_err(exact_error)?;
        }
        let ran = depth_stride != 0 && node_depth % depth_stride as usize == 0;
        let initial: Vec<_> = node_lb
            .iter()
            .zip(&node_ub)
            .map(|(&lo, &hi)| discopt_core::presolve::fbbt::Interval::new(lo, hi))
            .collect();
        let (bounds, contradictions, refusals, input_domain_empty) =
            self.project_exact(initial, if ran { max_iter } else { 0 }, None)?;
        let changes = bounds
            .iter()
            .zip(node_lb.iter().zip(&node_ub))
            .map(|(b, (&lo, &hi))| usize::from(b.lo != lo) + usize::from(b.hi != hi))
            .sum::<usize>();
        let out = PyDict::new(py);
        out.set_item(
            "lb",
            numpy::PyArray1::from_vec(py, bounds.iter().map(|b| b.lo).collect())
                .into_any()
                .unbind(),
        )?;
        out.set_item(
            "ub",
            numpy::PyArray1::from_vec(py, bounds.iter().map(|b| b.hi).collect())
                .into_any()
                .unbind(),
        )?;
        out.set_item("bounds_tightened", changes)?;
        out.set_item(
            "infeasible",
            input_domain_empty || !contradictions.is_empty(),
        )?;
        out.set_item("source_row_contradictions", contradictions)?;
        out.set_item("exact_refusals", refusals)?;
        out.set_item("domain_kind", "private_source_descendant")?;
        out.set_item("domain_scope", "caller_supplied_private_box")?;
        out.set_item("input_domain_empty", input_domain_empty)?;
        out.set_item("domain_contradiction", input_domain_empty)?;
        out.set_item(
            "domain_empty",
            input_domain_empty || bounds.iter().any(|b| b.lo > b.hi),
        )?;
        out.set_item("domain_lb", node_lb.clone())?;
        out.set_item("domain_ub", node_ub.clone())?;
        out.set_item("subtol_repaired", 0)?;
        out.set_item("ran", ran)?;
        out.set_item("array_rows", py.None())?;
        out.set_item("array_rows_added", 0)?;
        out.set_item("array_rows_on_hull", 0)?;
        self.export_value(py, out)
    }

    /// Run the presolve orchestrator (item A1 of issue #53) to a fixed
    /// point and return the tightened model plus a structured stats dict.
    ///
    /// `passes`, when given, is a list of pass identifiers controlling
    /// which kernels run and in what order. Recognised identifiers:
    /// `"eliminate"`, `"aggregate"`, `"redundancy"`,
    /// `"polynomial_reform"`, `"simplify"`, `"implied_bounds"`,
    /// `"fbbt"`, `"fbbt_fixed_point"`, `"probing"`, `"scaling"`,
    /// `"cliques"`, `"reduced_cost_fixing"`.
    ///
    /// `passes` must be a plain list or tuple of bounded pass names; native
    /// copies/objects are reserved before conversion, even for zero iterations.
    /// Reduced-cost inference is suspended. Providing its optional data refuses
    /// before reading or copying any unused numerical vectors.
    /// Default order matches the historical
    /// `_relax/presolve_pipeline.py:run_root_presolve` behaviour:
    /// `["eliminate", "simplify", "fbbt", "probing"]`. Polynomial
    /// reformulation is opt-in (it changes variable indexing).
    ///
    /// `max_iterations` caps the number of full sweeps over the pass
    /// list. `time_limit_ms` and `work_unit_budget` cap wall time and
    /// pass-defined work units; 0 disables a budget.
    ///
    /// Returns `(new_repr, stats)` where `stats` carries:
    /// - `terminated_by`: one of `"NoProgress"`, `"IterationCap"`,
    ///   `"TimeBudget"`, `"WorkBudget"`, `"Infeasible"`.
    /// - `iterations`: number of full sweeps run.
    /// - `bounds_lo`, `bounds_hi`: numpy arrays of final tightened
    ///   per-block variable bounds.
    /// - `deltas`: list of per-pass dicts (chronological).
    #[pyo3(signature = (
        passes=None,
        max_iterations=16,
        time_limit_ms=0,
        work_unit_budget=0,
        fbbt_max_iter=20,
        fbbt_tol=1e-8,
        reduced_cost_info=None,
    ))]
    fn presolve(
        &self,
        py: Python<'_>,
        passes: Option<&Bound<'_, PyAny>>,
        max_iterations: u32,
        time_limit_ms: u64,
        work_unit_budget: u64,
        fbbt_max_iter: usize,
        fbbt_tol: f64,
        reduced_cost_info: Option<Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        let deadline = exact_deadline_ms(Some(time_limit_ms))?;
        drop(self.exact_guard_until(deadline)?);
        if self.is_canonical {
            self.exact_guard()?.refuse(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:presolve requires original source representation",
            ));
        }
        use discopt_core::presolve::{
            AggregatePass, CliquePass, CoefficientStrengtheningPass, EliminatePass,
            FactorableElimPass, FbbtFixedPointPass, FbbtPass, ImpliedBoundsPass,
            OrchestratorOptions, PolynomialReformPass, PresolvePass, ProbingPass,
            ReducedCostFixingPass, ReductionConstraintsPass, RedundancyPass, ScalingPass,
            SimplifyPass,
        };

        // This consequence is suspended; never copy arbitrary unused vectors.
        if reduced_cost_info.is_some() {
            self.refuse_exact(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:reduced-cost inference is suspended",
            ));
        }
        let count = if let Some(raw) = passes {
            if !raw.is_exact_instance_of::<pyo3::types::PyList>()
                && !raw.is_exact_instance_of::<pyo3::types::PyTuple>()
            {
                self.refuse_exact(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
            raw.len()?
        } else {
            6
        };
        let mut context = self.exact_guard()?;
        let Some(payload) = count.checked_mul(512).and_then(|n| n.checked_add(512)) else {
            context.refuse(Refusal::Budget);
            return Err(exact_error(Refusal::Budget));
        };
        // Covers owned names, their bounded UTF8 conversion, trait objects and
        // the two vectors. Caller-owned Python containers are not copied first.
        context
            .charge_capture(count * 2 + 1, 0, payload)
            .map_err(exact_error)?;
        let mut pass_names = Vec::with_capacity(count);
        if let Some(raw) = passes {
            for index in 0..count {
                context.poll().map_err(exact_error)?;
                let value = if let Ok(list) = raw.downcast::<pyo3::types::PyList>() {
                    list.get_item(index)?
                } else {
                    raw.downcast::<pyo3::types::PyTuple>()?.get_item(index)?
                };
                if !value.is_exact_instance_of::<PyString>() {
                    context.refuse(Refusal::Source);
                    return Err(exact_error(Refusal::Source));
                }
                if value.len()? > 64 {
                    context.refuse(Refusal::Budget);
                    return Err(exact_error(Refusal::Budget));
                }
                let name = value.downcast::<PyString>()?.to_str()?;
                if name.len() > 64 {
                    context.refuse(Refusal::Budget);
                    return Err(exact_error(Refusal::Budget));
                }
                pass_names.push(name.to_owned());
            }
        } else {
            pass_names.extend(
                [
                    "eliminate",
                    "factorable_elim",
                    "simplify",
                    "coefficient_strengthening",
                    "fbbt",
                    "probing",
                ]
                .into_iter()
                .map(str::to_owned),
            );
        }
        context.poll().map_err(exact_error)?;
        drop(context);

        let mut pass_objs: Vec<Box<dyn PresolvePass>> = Vec::with_capacity(pass_names.len());
        for name in &pass_names {
            self.exact_guard()?.poll().map_err(exact_error)?;
            let p: Box<dyn PresolvePass> = match name.as_str() {
                "eliminate" => Box::new(EliminatePass::default()),
                "aggregate" => Box::new(AggregatePass),
                "redundancy" => Box::new(RedundancyPass),
                "implied_bounds" => Box::new(ImpliedBoundsPass),
                "polynomial_reform" => Box::new(PolynomialReformPass::default()),
                "simplify" => Box::new(SimplifyPass::default()),
                "fbbt" => Box::new(FbbtPass {
                    max_iter: fbbt_max_iter,
                    tol: fbbt_tol,
                    incumbent_bound: None,
                }),
                "fbbt_fixed_point" => Box::new(FbbtFixedPointPass {
                    tol: fbbt_tol,
                    max_visits: 0,
                }),
                "scaling" => Box::new(ScalingPass),
                "cliques" => Box::new(CliquePass),
                "reduced_cost_fixing" => Box::new(ReducedCostFixingPass::default()),
                "reduction_constraints" => Box::new(ReductionConstraintsPass),
                "coefficient_strengthening" => Box::new(CoefficientStrengtheningPass),
                "factorable_elim" => Box::new(FactorableElimPass),
                "probing" => Box::new(ProbingPass::default()),
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown presolve pass: {}",
                        other
                    )));
                }
            };
            pass_objs.push(p);
        }

        let opts = OrchestratorOptions {
            max_iterations,
            time_limit_ms,
            work_unit_budget,
            pass_order: pass_objs,
        };
        self.exact_guard()?
            .charge_capture(
                self.inner.variables.len() * 2,
                0,
                self.inner.variables.len() * 16,
            )
            .map_err(exact_error)?;
        let result = discopt_core::presolve::orchestrator::run_with_exact(
            self.clone_model(&self.inner)?,
            opts,
            self.exact_owner()?.clone(),
        );

        // Build stats dict. Exact identities are source-wide; this presolve
        // consequence is scoped to precisely the wrapper's supplied domain.
        self.exact_guard()?
            .charge_capture(result.bounds.len() * 2, 0, result.bounds.len() * 16)
            .map_err(exact_error)?;
        let stats = PyDict::new(py);
        let scope = match &result.domain_scope {
            discopt_core::presolve::pass::DomainScope::Original => "original_source_box",
            discopt_core::presolve::pass::DomainScope::Restricted { .. } => {
                "private_source_descendant"
            }
            discopt_core::presolve::pass::DomainScope::Refused => "refused",
        };
        stats.set_item("domain_scope", scope)?;
        stats.set_item("domain_contradiction", result.domain_contradiction)?;
        stats.set_item(
            "input_domain_lb",
            self.inner
                .variables
                .iter()
                .map(|v| v.lb[0])
                .collect::<Vec<_>>(),
        )?;
        stats.set_item(
            "input_domain_ub",
            self.inner
                .variables
                .iter()
                .map(|v| v.ub[0])
                .collect::<Vec<_>>(),
        )?;
        stats.set_item("terminated_by", format!("{:?}", result.terminated_by))?;
        stats.set_item("source_row_contradiction", result.source_row_contradiction)?;
        stats.set_item(
            "source_refusal",
            result.source_refusal.map(|e| format!("{e:?}")),
        )?;
        stats.set_item(
            "subtol_crossings_repaired",
            result.subtol_crossings_repaired,
        )?;
        stats.set_item("iterations", result.iterations)?;
        let lbs: Vec<f64> = result.bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<f64> = result.bounds.iter().map(|b| b.hi).collect();
        let lb_arr = numpy::PyArray1::from_vec(py, lbs);
        let ub_arr = numpy::PyArray1::from_vec(py, ubs);
        stats.set_item("bounds_lo", lb_arr.into_any().unbind())?;
        stats.set_item("bounds_hi", ub_arr.into_any().unbind())?;

        let deltas_list = pyo3::types::PyList::empty(py);
        for d in &result.deltas {
            {
                let mut context = self.exact_guard()?;
                context.charge_capture(1, 0, 512).map_err(exact_error)?;
                for (count, size) in [
                    (
                        d.source_row_contradictions.len(),
                        std::mem::size_of::<usize>(),
                    ),
                    (d.exact_refusals.len(), 128),
                    (d.constraints_removed.len(), std::mem::size_of::<usize>()),
                    (d.constraints_rewritten.len(), std::mem::size_of::<usize>()),
                    (d.vars_fixed.len(), std::mem::size_of::<(usize, f64)>()),
                    (
                        d.structure.cliques.len(),
                        std::mem::size_of::<(usize, usize)>(),
                    ),
                    (
                        d.structure.convex_constraints.len(),
                        std::mem::size_of::<usize>(),
                    ),
                    (
                        d.structure.redundant_constraints.len(),
                        std::mem::size_of::<usize>(),
                    ),
                ] {
                    let Some(bytes) = count.checked_mul(size) else {
                        context.refuse(Refusal::Budget);
                        return Err(exact_error(Refusal::Budget));
                    };
                    context
                        .charge_capture(count, 0, bytes)
                        .map_err(exact_error)?;
                }
                for a in &d.vars_aggregated {
                    context
                        .charge_capture(
                            a.sources.len() + a.coeffs.len() + 1,
                            0,
                            (a.sources.len() + a.coeffs.len()) * 8 + 128,
                        )
                        .map_err(exact_error)?;
                }
                for scales in [&d.row_scales, &d.col_scales].into_iter().flatten() {
                    context
                        .charge_capture(scales.len(), 0, scales.len() * 8)
                        .map_err(exact_error)?;
                }
            }
            let dd = PyDict::new(py);
            dd.set_item("pass_name", d.pass_name)?;
            dd.set_item(
                "source_row_contradictions",
                d.source_row_contradictions.clone(),
            )?;
            dd.set_item(
                "exact_refusals",
                d.exact_refusals
                    .iter()
                    .map(|(i, e)| (*i, format!("{e:?}")))
                    .collect::<Vec<_>>(),
            )?;
            dd.set_item("source_refusal", d.source_refusal.map(|e| format!("{e:?}")))?;
            dd.set_item("domain_contradiction", d.domain_contradiction)?;
            dd.set_item("suspended", d.suspended)?;
            dd.set_item("pass_iter", d.pass_iter)?;
            dd.set_item("bounds_tightened", d.bounds_tightened)?;
            dd.set_item("aux_vars_introduced", d.aux_vars_introduced)?;
            dd.set_item("aux_constraints_introduced", d.aux_constraints_introduced)?;
            dd.set_item("constraints_removed", d.constraints_removed.clone())?;
            dd.set_item("constraints_rewritten", d.constraints_rewritten.clone())?;
            dd.set_item("vars_fixed", d.vars_fixed.clone())?;
            let aggs = pyo3::types::PyList::empty(py);
            for a in &d.vars_aggregated {
                let ad = PyDict::new(py);
                ad.set_item("target", a.target)?;
                ad.set_item("sources", a.sources.clone())?;
                ad.set_item("coeffs", a.coeffs.clone())?;
                ad.set_item("constant", a.constant)?;
                aggs.append(ad)?;
            }
            dd.set_item("vars_aggregated", aggs)?;
            if let Some(rs) = &d.row_scales {
                dd.set_item("row_scales", rs.clone())?;
            }
            if let Some(cs) = &d.col_scales {
                dd.set_item("col_scales", cs.clone())?;
            }
            if let Some(r) = d.worst_row_dynamic_range {
                dd.set_item("worst_row_dynamic_range", r)?;
            }
            if let Some(c) = d.worst_col_dynamic_range {
                dd.set_item("worst_col_dynamic_range", c)?;
            }
            if !d.structure.cliques.is_empty() {
                let edges: Vec<(usize, usize)> = d.structure.cliques.clone();
                dd.set_item("cliques", edges)?;
            }
            if !d.structure.convex_constraints.is_empty() {
                dd.set_item("convex_constraints", d.structure.convex_constraints.clone())?;
            }
            // #1053: rows proved redundant but NOT removed (a BoundsOnly
            // pass cannot remove one). Distinct from `constraints_removed`
            // above, which reports rows that are actually gone.
            if !d.structure.redundant_constraints.is_empty() {
                dd.set_item(
                    "redundant_constraints",
                    d.structure.redundant_constraints.clone(),
                )?;
            }
            dd.set_item("work_units", d.work_units)?;
            dd.set_item("wall_time_ms", d.wall_time_ms)?;
            deltas_list.append(dd)?;
        }
        stats.set_item("deltas", deltas_list)?;

        self.export_value(py, (self.shared_view(py, result.model)?, stats))
    }

    /// Substitution is suspended. Return an unchanged private-domain view and
    /// an identity postsolve chain with an explicit refusal reason.
    #[pyo3(signature = (max_sweeps=4))]
    fn substitute(&self, max_sweeps: usize) -> PyResult<PyObject> {
        let _ = max_sweeps;
        self.exact_guard()?
            .charge_capture(1, 0, std::mem::size_of::<PySubstitutionChain>() + 64)
            .map_err(exact_error)?;
        Python::with_gil(|py| {
            self.export_value(
                py,
                (
                    self.shared_view(py, self.clone_model(&self.inner)?)?,
                    PySubstitutionChain {
                        exact: self.exact_owner()?.clone(),
                        chain: Vec::new(),
                        refused: Some("exact-affine:suspended:substitution".to_string()),
                    },
                ),
            )
        })
    }

    /// Numerical objective and maximum violations on the detached canonical
    /// view, using bounded finite proof-point input. These floating residuals
    /// are approximate; exact_row supplies the separate original-row verdict.
    /// Returns `(objective, max_constraint_violation, max_bound_violation)`.
    fn evaluate_point(&self, x: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        use discopt_core::expr::ConstraintSense;
        let width = {
            let context = self.exact_guard()?;
            context.poll().map_err(exact_error)?;
            context.source().n_vars
        };
        let py = x.py();
        let x = self.read_proof_vector(x, width, true)?;
        if x.len() != self.inner.n_vars {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "point has {} entries, model has {} scalar vars",
                x.len(),
                self.inner.n_vars
            )));
        }
        let model = self.numerical_model()?;
        let obj = model.evaluate_objective(&x);
        let mut max_con = 0.0f64;
        for c in &model.constraints {
            let v = model.evaluate_expr(c.body, &x);
            let viol = match c.sense {
                ConstraintSense::Eq => (v - c.rhs).abs(),
                ConstraintSense::Le => (v - c.rhs).max(0.0),
                ConstraintSense::Ge => (c.rhs - v).max(0.0),
            };
            if viol.is_nan() {
                return self.export_value(py, (obj, f64::NAN, f64::NAN));
            }
            max_con = max_con.max(viol);
        }
        let mut max_bnd = 0.0f64;
        for v in &self.inner.variables {
            for k in 0..v.size {
                let xi = x[v.offset + k];
                let lo = *v.lb.get(k).unwrap_or(&f64::NEG_INFINITY);
                let hi = *v.ub.get(k).unwrap_or(&f64::INFINITY);
                max_bnd = max_bnd.max((lo - xi).max(0.0)).max((xi - hi).max(0.0));
            }
        }
        self.export_value(py, (obj, max_con, max_bnd))
    }
}

/// Postsolve payload for [`PyModelRepr::substitute`].
///
/// Retains the same source/work owner for the suspended identity transform.
/// Nonempty unqualified reconstruction chains refuse rather than invoking a raw
/// legacy postsolve helper.
#[pyclass(name = "SubstitutionChain")]
pub struct PySubstitutionChain {
    exact: SharedContext,
    chain: Vec<discopt_core::presolve::SubstitutionStats>,
    refused: Option<String>,
}

#[pymethods]
impl PySubstitutionChain {
    /// Number of substitution sweeps applied.
    #[getter]
    fn n_sweeps(&self) -> usize {
        self.chain.len()
    }

    /// Why the pass declined to run at all, if it did.
    #[getter]
    fn refused(&self) -> PyResult<Option<String>> {
        let mut context = self
            .exact
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?;
        context
            .charge_capture(1, 0, self.refused.as_ref().map_or(0, String::len))
            .map_err(exact_error)?;
        Ok(self.refused.clone())
    }

    /// Total variable blocks eliminated across all sweeps.
    #[getter]
    fn variables_eliminated(&self) -> usize {
        self.chain.iter().map(|s| s.variables_eliminated).sum()
    }

    /// Per-sweep counter dicts, oldest first.
    fn sweep_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let _gc = CaptureGcGuard::new(py);
        let mut context = self
            .exact
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?;
        context
            .charge_capture(self.chain.len() + 1, 0, 256)
            .map_err(exact_error)?;
        for st in &self.chain {
            context
                .charge_capture(1, 0, st.aborted.as_ref().map_or(0, String::len) + 256)
                .map_err(exact_error)?;
        }
        let out = pyo3::types::PyList::empty(py);
        for st in &self.chain {
            let d = PyDict::new(py);
            d.set_item("variables_eliminated", st.variables_eliminated)?;
            d.set_item("equalities_dropped", st.equalities_dropped)?;
            d.set_item("candidate_rows", st.candidate_rows)?;
            d.set_item("cycles_rejected", st.cycles_rejected)?;
            d.set_item("pivots_rejected", st.pivots_rejected)?;
            d.set_item("growth_rejected", st.growth_rejected)?;
            d.set_item("ineligible_rejected", st.ineligible_rejected)?;
            d.set_item("infeasible_detected", st.infeasible_detected)?;
            d.set_item("aborted", st.aborted.clone())?;
            out.append(d)?;
        }
        context.poll().map_err(exact_error)?;
        Ok(out.into_any().unbind())
    }

    /// Definition records for sweep `i`, as
    /// `{"eliminated_block", "kind", ...}` dicts.
    fn records(&self, py: Python<'_>, sweep: usize) -> PyResult<PyObject> {
        let _gc = CaptureGcGuard::new(py);
        let mut context = self
            .exact
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?;
        context.poll().map_err(exact_error)?;
        let st = self
            .chain
            .get(sweep)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err(format!("no sweep {sweep}")))?;
        context
            .charge_capture(
                st.records.len(),
                0,
                st.records
                    .len()
                    .checked_mul(256)
                    .ok_or_else(|| exact_error(Refusal::Budget))?,
            )
            .map_err(exact_error)?;
        let out = pyo3::types::PyList::empty(py);
        for r in &st.records {
            context.poll().map_err(exact_error)?;
            let rd = PyDict::new(py);
            rd.set_item("eliminated_block", r.eliminated_block)?;
            match r.def {
                discopt_core::presolve::SubstDef::Fixed(v) => {
                    rd.set_item("kind", "fixed")?;
                    rd.set_item("value", v)?;
                }
                discopt_core::presolve::SubstDef::Affine {
                    source_block,
                    coeff,
                    offset,
                } => {
                    rd.set_item("kind", "affine")?;
                    rd.set_item("source_block", source_block)?;
                    rd.set_item("coeff", coeff)?;
                    rd.set_item("offset", offset)?;
                }
            }
            out.append(rd)?;
        }
        context.poll().map_err(exact_error)?;
        Ok(out.into_any().unbind())
    }

    /// Return a source-width identity point through the shared bounded input
    /// protocol. Unqualified nonidentity reconstruction explicitly refuses.
    fn postsolve(&self, x: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let _array_type = x.py().get_type::<numpy::PyUntypedArray>();
        let mut context = self
            .exact
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?;
        context.poll().map_err(exact_error)?;
        if !self.chain.is_empty() {
            context.refuse(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let width = context.source().n_vars;
        drop(context);
        let values = copy_proof_vector(&self.exact, x, width, true)?;
        let output = values.into_py_any(x.py())?;
        self.exact
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?
            .poll()
            .map_err(exact_error)?;
        Ok(output)
    }
}

// ─────────────────────────────────────────────────────────────
// model_to_repr: Convert Python Model -> Rust ModelRepr
// ─────────────────────────────────────────────────────────────

/// Capture supported scalar source or reuse the same operation's detached image.
/// Builder/array/logic/parameter layouts explicitly refuse; they cannot bypass
/// the exact owner through a standalone representation conversion.
#[pyfunction]
#[pyo3(signature = (model, builder=None, time_limit=None))]
pub fn model_to_repr(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    builder: Option<&mut PyModelBuilder>,
    time_limit: Option<f64>,
) -> PyResult<PyObject> {
    LabelReleaseGuard::check()?;
    label_release_completed(py,model)?;
    let deadline = exact_deadline(time_limit);
    // Resolve only operation ownership before source capture starts. This call
    // reads a ContextVar and identity, never the mutable expression graph. A
    // repeated direct conversion/fallback must retain the same remaining work.
    let active=LABEL_VARIABLE.get().ok_or_else(||exact_error(Refusal::Source))?.bind(py).call_method0("get")?;
    let associated=label_slot_read(py,model,true)?;
    if let Some(root)=label_active_root(py)?{
        let s=root.borrow(py);
        if !s.model.bind(py).is(model){
            if let Some(rep)=s.representation.as_ref(){rep.bind(py).borrow().refuse_exact(Refusal::Source);}
            return Err(exact_error(Refusal::Source));
        }
        if let Some(rep)=s.representation.as_ref(){
            if !associated.is(rep.bind(py)){
                rep.bind(py).borrow().refuse_exact(Refusal::Source);
                return Err(exact_error(Refusal::Source));
            }
        }
    }
    if let Ok(scope)=associated.extract::<Py<LabelScope>>(){
        let mut s=scope.borrow_mut(py);
        if !s.capture_ready{return Err(exact_error(Refusal::Source));}
        s.capture_ready=false;
    }else if !associated.is_none(){
        let original=associated.extract::<PyRef<'_,PyModelRepr>>()?;
        let owner=original.retained_label_owner(py)?.ok_or_else(||exact_error(Refusal::Source))?;
        if !active.is(owner.operation.bind(py)){
            original.refuse_exact(Refusal::Source);return Err(exact_error(Refusal::Source));
        }
    }else if !active.is_none(){
        // An active operation for another model or a lost original association
        // is never authority for creating a fresh Context.
        return Err(exact_error(Refusal::Source));
    }
    if builder.is_some() || deadline.is_err() {
        if !active.is_none() {
            if let Ok(rep)=label_slot_read(py,&active,false)?.extract::<PyRef<'_,PyModelRepr>>(){rep.refuse_exact(Refusal::Source);}
        }
        return Err(deadline
            .err()
            .unwrap_or_else(|| exact_error(Refusal::Source)));
    }
    let deadline = deadline?;
    if !active.is_none() {
        let pinned=label_slot_read(py,&active,false)?;
        let original_native=pinned.extract::<PyRef<'_,PyModelRepr>>()?;
        if !original_native.retained_label_owner(py)?.is_some_and(|o|o.model.bind(py).is(model)) {
            original_native.refuse_exact(Refusal::Source);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:fallback source differs from active operation",
            ));
        }
        let original=pinned;
        let original: PyRef<'_, PyModelRepr> = original.extract()?;
        if original
            .source_pins
            .first()
            .is_none_or(|p| !p.bind(py).is(model))
        {
            original.refuse_exact(Refusal::Source);
            return Err(exact_error(Refusal::Source));
        }
        let source = {
            let mut context = original.exact_guard()?;
            context.set_deadline(deadline);
            context.poll().map_err(exact_error)?;
            context.reserve_source_copy().map_err(exact_error)?;
            context.source().clone()
        };
        // Domain vectors are private to the returned view. A temporary narrowed
        // repr cannot become the initial source box of a later conversion.
        let view = original.shared_view(py, source)?;
        return original.export_value(py, view);
    }
    let captured = capture_scalar_model(py, model, deadline)?;
    let owner = captured.exact_owner()?.clone();
    let output = captured.into_py_any(py)?;
    owner
        .lock()
        .map_err(|_| exact_error(Refusal::Source))?
        .poll()
        .map_err(exact_error)?;
    Ok(output)
}

// ─────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────

/// Reserve every actual native model copy through the operation owner.
fn reserve_model_copy(context: &mut Context, model: &ModelRepr) -> PyResult<()> {
    context.reserve_model_copy(model).map_err(exact_error)
}

fn metadata_charge(
    owner: &mut Option<MutexGuard<'_, Context>>,
    ops: usize,
    payload: Option<usize>,
) -> PyResult<()> {
    if let Some(context) = owner.as_mut() {
        let Some(payload) = payload else {
            context.refuse(Refusal::Budget);
            return Err(exact_error(Refusal::Budget));
        };
        context
            .charge_capture(ops, 0, payload)
            .map_err(exact_error)?;
    }
    Ok(())
}
fn poll_metadata(owner: &Option<MutexGuard<'_, Context>>) -> PyResult<()> {
    if let Some(context) = owner.as_ref() {
        context.poll().map_err(exact_error)?;
    }
    Ok(())
}

fn copy_proof_vector(
    owner: &SharedContext,
    raw: &Bound<'_, PyAny>,
    width: usize,
    finite: bool,
) -> PyResult<Vec<f64>> {
    owner
        .lock()
        .map_err(|_| exact_error(Refusal::Source))?
        .poll()
        .map_err(exact_error)?;
    let result = (|| -> Result<Vec<f64>, Refusal> {
        if proof_vector_width(raw)? != width {
            return Err(Refusal::Source);
        }
        // Both conversion passes, the final owned f64 buffer, and fixed
        // dtype/backing inspection are reserved before native allocation.
        let payload = width
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|n| n.checked_add(256))
            .ok_or(Refusal::Budget)?;
        let ops = width
            .checked_mul(2)
            .and_then(|n| n.checked_add(16))
            .ok_or(Refusal::Budget)?;
        owner
            .lock()
            .map_err(|_| Refusal::Source)?
            .reserve_label_publication(ops, width, payload)?;
        let _gc = CaptureGcGuard::new(raw.py());
        if raw.is_exact_instance_of::<PyList>() || raw.is_exact_instance_of::<PyTuple>() {
            // Validate every scalar before allocating the native vector.
            for i in 0..width {
                owner.lock().map_err(|_| Refusal::Source)?.poll()?;
                let value = proof_sequence_item(raw, i)?;
                proof_scalar(&value, finite)?;
            }
            let mut values = Vec::with_capacity(width);
            for i in 0..width {
                owner.lock().map_err(|_| Refusal::Source)?.poll()?;
                values.push(proof_scalar(&proof_sequence_item(raw, i)?, finite)?);
            }
            owner.lock().map_err(|_| Refusal::Source)?.poll()?;
            return Ok(values);
        }
        let array = immutable_proof_array(raw, width)?;
        let borrow = array.try_readonly().map_err(|_| Refusal::Source)?;
        let source = borrow.as_slice().map_err(|_| Refusal::Source)?;
        for &value in source {
            owner.lock().map_err(|_| Refusal::Source)?.poll()?;
            if value.is_nan() || finite && !value.is_finite() {
                return Err(Refusal::Source);
            }
        }
        let mut values = Vec::with_capacity(width);
        for &value in source {
            owner.lock().map_err(|_| Refusal::Source)?.poll()?;
            values.push(value);
        }
        owner.lock().map_err(|_| Refusal::Source)?.poll()?;
        Ok(values)
    })();
    match result {
        Ok(values) => Ok(values),
        Err(reason) => {
            let reason = owner
                .lock()
                .map_err(|_| exact_error(Refusal::Source))?
                .refuse(reason);
            Err(exact_error(reason))
        }
    }
}

fn proof_vector_width(raw: &Bound<'_, PyAny>) -> Result<usize, Refusal> {
    if raw.is_exact_instance_of::<PyList>() {
        return Ok(raw.downcast::<PyList>().map_err(|_| Refusal::Source)?.len());
    }
    if raw.is_exact_instance_of::<PyTuple>() {
        return Ok(raw
            .downcast::<PyTuple>()
            .map_err(|_| Refusal::Source)?
            .len());
    }
    if !raw.is_exact_instance_of::<numpy::PyUntypedArray>() {
        return Err(Refusal::Source);
    }
    let array = raw
        .downcast::<numpy::PyUntypedArray>()
        .map_err(|_| Refusal::Source)?;
    if array.ndim() != 1 {
        return Err(Refusal::Source);
    }
    Ok(array.shape()[0])
}
fn proof_sequence_item<'py>(
    raw: &Bound<'py, PyAny>,
    index: usize,
) -> Result<Bound<'py, PyAny>, Refusal> {
    if raw.is_exact_instance_of::<PyList>() {
        raw.downcast::<PyList>()
            .map_err(|_| Refusal::Source)?
            .get_item(index)
            .map_err(|_| Refusal::Source)
    } else if raw.is_exact_instance_of::<PyTuple>() {
        raw.downcast::<PyTuple>()
            .map_err(|_| Refusal::Source)?
            .get_item(index)
            .map_err(|_| Refusal::Source)
    } else {
        Err(Refusal::Source)
    }
}
fn proof_scalar(raw: &Bound<'_, PyAny>, finite: bool) -> Result<f64, Refusal> {
    let value = if raw.is_exact_instance_of::<pyo3::types::PyFloat>() {
        raw.extract::<f64>().map_err(|_| Refusal::Source)?
    } else if raw.is_exact_instance_of::<pyo3::types::PyInt>() {
        let integer = raw.extract::<i64>().map_err(|_| Refusal::Export)?;
        let value = integer as f64;
        if value as i128 != integer as i128 {
            return Err(Refusal::Export);
        }
        value
    } else {
        return Err(Refusal::Source);
    };
    if value.is_nan() || finite && !value.is_finite() {
        return Err(Refusal::Source);
    }
    Ok(value)
}
/// Establish the entire immutable native f64 span before any Rust data reference.
fn immutable_proof_array<'py>(
    raw: &Bound<'py, PyAny>,
    width: usize,
) -> Result<Bound<'py, numpy::PyArray1<f64>>, Refusal> {
    if !raw.is_exact_instance_of::<numpy::PyUntypedArray>() {
        return Err(Refusal::Source);
    }
    let untyped = raw
        .downcast::<numpy::PyUntypedArray>()
        .map_err(|_| Refusal::Source)?;
    if untyped.ndim() != 1
        || untyped.shape()[0] != width
        || !untyped.is_c_contiguous()
        || untyped.dtype().is_native_byteorder() != Some(true)
    {
        return Err(Refusal::Source);
    }
    let array = raw
        .downcast::<numpy::PyArray1<f64>>()
        .map_err(|_| Refusal::Source)?;
    let mut base = raw.getattr("base").map_err(|_| Refusal::Source)?;
    let mut backing = None;
    for _ in 0..8 {
        if base.is_exact_instance_of::<PyBytes>() {
            backing = Some(base);
            break;
        }
        if !base.is_exact_instance_of::<numpy::PyUntypedArray>() {
            return Err(Refusal::Source);
        }
        base = base.getattr("base").map_err(|_| Refusal::Source)?;
    }
    let backing = backing.ok_or(Refusal::Source)?;
    let bytes = backing
        .downcast::<PyBytes>()
        .map_err(|_| Refusal::Source)?
        .as_bytes();
    let start = bytes.as_ptr() as usize;
    let address = array.data() as usize;
    let length = width
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(Refusal::Budget)?;
    let offset = address.checked_sub(start).ok_or(Refusal::Source)?;
    if address % std::mem::align_of::<f64>() != 0
        || offset.checked_add(length).ok_or(Refusal::Source)? > bytes.len()
    {
        return Err(Refusal::Source);
    }
    Ok(array.clone())
}

fn exact_error(reason: Refusal) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!("exact-affine:{reason:?}"))
}

fn exact_deadline_ms(milliseconds: Option<u64>) -> PyResult<Option<std::time::Instant>> {
    match milliseconds.filter(|&m| m > 0) {
        None => Ok(None),
        Some(m) => std::time::Instant::now()
            .checked_add(std::time::Duration::from_millis(m))
            .map(Some)
            .ok_or_else(|| exact_error(Refusal::Budget)),
    }
}

fn exact_deadline(seconds: Option<f64>) -> PyResult<Option<std::time::Instant>> {
    match seconds {
        None => Ok(None),
        Some(s) if s.is_finite() && s >= 0.0 => {
            let duration = std::time::Duration::try_from_secs_f64(s)
                .map_err(|_| exact_error(Refusal::Budget))?;
            std::time::Instant::now()
                .checked_add(duration)
                .map(Some)
                .ok_or_else(|| exact_error(Refusal::Budget))
        }
        _ => Err(exact_error(Refusal::Source)),
    }
}

/// Keep implicit cyclic-GC finalizers from running while instance dictionaries
/// are materialized. The GIL stays held; the previous GC state is restored on
/// every exit, including source/resource refusal.
struct CaptureGcGuard<'py> {
    was_enabled: bool,
    _gil: Python<'py>,
}
impl<'py> CaptureGcGuard<'py> {
    fn new(py: Python<'py>) -> Self {
        // SAFETY: the caller holds the GIL; these C APIs only change GC state.
        Self {
            was_enabled: unsafe { pyo3::ffi::PyGC_Disable() != 0 },
            _gil: py,
        }
    }
}
impl Drop for CaptureGcGuard<'_> {
    fn drop(&mut self) {
        if self.was_enabled {
            // SAFETY: _gil pins this guard to the GIL-held capture lifetime.
            unsafe {
                pyo3::ffi::PyGC_Enable();
            }
        }
    }
}

/// Raw dictionary access for one GIL-held capture. Validation is cached only
/// during that capture; exact string keys prevent a colliding arbitrary key
/// from dispatching Python __eq__ during a field lookup.
struct SourceReader<'py> {
    dictionaries: std::collections::HashMap<usize, Bound<'py, PyDict>>,
    charge: CaptureCharge,
    owner: Option<SharedContext>,
    deadline: Option<std::time::Instant>,
}
impl<'py> SourceReader<'py> {
    fn poll(&self) -> PyResult<()> {
        if self
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err(exact_error(Refusal::Budget));
        }
        if let Some(owner) = self.owner.as_ref() {
            owner
                .lock()
                .map_err(|_| exact_error(Refusal::Source))?
                .poll()
                .map_err(exact_error)?;
        }
        Ok(())
    }
    fn reserve(&mut self, nodes: usize, edges: usize, payload: usize) -> PyResult<()> {
        self.poll()?;
        self.charge.reserve(nodes, edges, payload, &self.owner)
    }
    fn dictionary(&mut self, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        self.poll()?;
        let id = obj.as_ptr() as usize;
        self.reserve(1,0,384)?;
        let raw = unsafe {Bound::<PyAny>::from_owned_ptr_or_err(
            obj.py(),pyo3::ffi::PyObject_GenericGetDict(obj.as_ptr(),std::ptr::null_mut()))?};
        let dict=raw.downcast::<PyDict>()?;
        let (entries,slots)=label_dictionary_shape(dict,512)?;
        self.reserve(entries+1,0,0)?;
        let mut bytes=0usize;let mut longest=0usize;
        for (key,_) in dict.iter(){
            if !key.is_exact_instance_of::<PyString>(){return Err(exact_error(Refusal::Source));}
            let n=unsafe{pyo3::ffi::PyUnicode_GetLength(key.as_ptr())} as usize;
            if n>256{return Err(exact_error(Refusal::Budget));}
            longest=longest.max(n);bytes+=4*n;
        }
        self.reserve(entries+slots*(2+longest)+bytes,0,bytes)?;
        self.dictionaries.insert(id,dict.clone());
        Ok(dict.clone())
    }
    fn optional(
        &mut self,
        obj: &Bound<'py, PyAny>,
        name: &str,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let dict = self.dictionary(obj)?;
        // Pay for a worst-case bounded collision walk as well as validation.
        self.reserve(dict.len() + 1, 0, 0)?;
        dict.get_item(name)
    }
    fn field(&mut self, obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        self.optional(obj, name)?
            .ok_or_else(|| exact_error(Refusal::Source))
    }
}
fn source_string(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if !obj.is_exact_instance_of::<PyString>() {
        return Err(exact_error(Refusal::Source));
    }
    if obj.len()? > 256 {
        return Err(exact_error(Refusal::Budget));
    }
    let value = obj.downcast::<PyString>()?.to_str()?;
    if value.len() > 256 {
        return Err(exact_error(Refusal::Budget));
    }
    Ok(value.to_owned())
}
fn stamp_usize(stamp: &mut Vec<u8>, n: usize) {
    stamp.extend_from_slice(&(n as u64).to_le_bytes());
}
fn stamp_string(stamp: &mut Vec<u8>, s: &str) {
    stamp_usize(stamp, s.len());
    stamp.extend_from_slice(s.as_bytes());
}
fn exact_scalar_buffer(
    obj: &Bound<'_, PyAny>,
    array_type: &Bound<'_, PyAny>,
    finite: bool,
) -> PyResult<f64> {
    if !obj.get_type().is(array_type) {
        return Err(exact_error(Refusal::Source));
    }
    // Establish immutable backing before creating any Rust reference to data.
    let mut base = obj.getattr("base")?;
    let mut immutable = false;
    for _ in 0..8 {
        if base.is_exact_instance_of::<PyBytes>() {
            immutable = true;
            break;
        }
        if !base.get_type().is(array_type) {
            return Err(exact_error(Refusal::Source));
        }
        base = base.getattr("base")?;
    }
    if !immutable {
        return Err(exact_error(Refusal::Source));
    }
    let untyped = obj.downcast::<numpy::PyUntypedArray>()?;
    if untyped.dtype().is_native_byteorder() != Some(true) || !untyped.shape().is_empty() {
        return Err(exact_error(Refusal::Source));
    }
    let raw_array = obj.downcast::<numpy::PyArrayDyn<f64>>()?;
    let backing = base.downcast::<PyBytes>()?.as_bytes();
    let start = backing.as_ptr() as usize;
    let address = raw_array.data() as usize;
    let offset = address.checked_sub(start);
    if address % std::mem::align_of::<f64>() != 0
        || offset
            .and_then(|n| n.checked_add(std::mem::size_of::<f64>()))
            .is_none_or(|end| end > backing.len())
    {
        return Err(exact_error(Refusal::Source));
    }
    // Only now may a typed Rust view borrow the scalar data.
    let array: numpy::PyReadonlyArrayDyn<f64> = obj.extract()?;
    let view = array.as_array();
    if !view.shape().is_empty() {
        return Err(exact_error(Refusal::Source));
    }
    let value = *view
        .iter()
        .next()
        .ok_or_else(|| exact_error(Refusal::Source))?;
    if finite && !value.is_finite() || value.is_nan() {
        return Err(exact_error(Refusal::Source));
    }
    Ok(value)
}

/// Detached scalar capture. The GIL is held throughout this bounded native walk;
/// exact source classes/dictionaries and immutable buffers exclude callbacks and
/// buffer writers. No Python evaluator or conversion hook is called here.
#[derive(Default)]
struct CaptureCharge {
    nodes: usize,
    edges: usize,
    payload: usize,
}
impl CaptureCharge {
    fn reserve(
        &mut self,
        nodes: usize,
        edges: usize,
        payload: usize,
        owner: &Option<SharedContext>,
    ) -> PyResult<()> {
        if nodes > 1_000_000 - self.nodes
            || edges > 65_536 - self.edges
            || payload > 32 * 1024 * 1024 - self.payload
        {
            return Err(exact_error(Refusal::Budget));
        }
        if let Some(context) = owner.as_ref() {
            context
                .lock()
                .map_err(|_| exact_error(Refusal::Source))?
                .charge_capture(nodes, edges, payload)
                .map_err(exact_error)?;
        }
        self.nodes += nodes;
        self.edges += edges;
        self.payload += payload;
        Ok(())
    }
}
struct ScalarCapture {
    inner: ModelRepr,
    pins: Vec<Py<PyAny>>,
    stamp: Vec<u8>,
    nodes: Vec<(usize, usize)>,
    charge: CaptureCharge,
    capacities: [usize; 21],
}
// Strong prepared references separate hookable module/type initialization
// from the final GIL-held raw source read. No import or enum lookup repeats in
// the checked publication phase.
struct CaptureTypes<'py> {
    classes: std::collections::HashMap<&'static str, Bound<'py, PyAny>>,
    array_type: Bound<'py, PyAny>,
    continuous_member: Bound<'py, PyAny>,
    binary_member: Bound<'py, PyAny>,
    integer_member: Bound<'py, PyAny>,
    minimize_member: Bound<'py, PyAny>,
    maximize_member: Bound<'py, PyAny>,
}
impl<'py> CaptureTypes<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let core = py.import("discopt.modeling.core")?;
        let numpy = py.import("numpy")?;
        // NumPy's first native type lookup imports its C-API capsule and can call
        // Python module hooks. Finish it before reading any Model dictionaries.
        let _native_array_type = py.get_type::<numpy::PyUntypedArray>();
        let array_type = numpy.getattr("ndarray")?;
        let names = [
            "SolveResult",
            "Model",
            "Variable",
            "Constant",
            "BinaryOp",
            "UnaryOp",
            "FunctionCall",
            "SumOverExpression",
            "Constraint",
            "Objective",
            "VarType",
            "ObjectiveSense",
        ];
        let classes: std::collections::HashMap<&str, Bound<'_, PyAny>> = names
            .iter()
            .map(|&n| Ok((n, core.getattr(n)?)))
            .collect::<PyResult<_>>()?;
        // Enum members carry semantic identity; mutable _value_ labels do not.
        // Resolve these exports before any source graph reads begin.
        let continuous_member = classes["VarType"].getattr("CONTINUOUS")?;
        let binary_member = classes["VarType"].getattr("BINARY")?;
        let integer_member = classes["VarType"].getattr("INTEGER")?;
        let minimize_member = classes["ObjectiveSense"].getattr("MINIMIZE")?;
        let maximize_member = classes["ObjectiveSense"].getattr("MAXIMIZE")?;
        Ok(Self {
            classes,
            array_type,
            continuous_member,
            binary_member,
            integer_member,
            minimize_member,
            maximize_member,
        })
    }
}
fn capture_scalar_source<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    deadline: Option<std::time::Instant>,
    owner: Option<SharedContext>,
    prepared: Option<&CaptureTypes<'py>>,
) -> PyResult<ScalarCapture> {
    use std::collections::{HashMap, HashSet};
    if let Some(context) = owner.as_ref() {
        context
            .lock()
            .map_err(|_| exact_error(Refusal::Source))?
            .poll()
            .map_err(exact_error)?;
    }
    if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
        return Err(exact_error(Refusal::Budget));
    }
    let mut reader = SourceReader {
        dictionaries: std::collections::HashMap::new(),
        charge: CaptureCharge::default(),
        owner,
        deadline,
    };
    // Fixed imports/type references/classes plus Operation/hash prefix. No
    // independent allowance: revalidation charges the existing owner first.
    reader.reserve(128, 0, 8192)?;
    let owned_types;
    let types = if let Some(types) = prepared {
        types
    } else {
        owned_types = CaptureTypes::new(py)?;
        &owned_types
    };
    let classes = &types.classes;
    let array_type = &types.array_type;
    let continuous_member = &types.continuous_member;
    let binary_member = &types.binary_member;
    let integer_member = &types.integer_member;
    let minimize_member = &types.minimize_member;
    let maximize_member = &types.maximize_member;
    if !model.get_type().is(&classes["Model"]) {
        return Err(exact_error(Refusal::Source));
    }
    reader.poll()?;
    let _gc_guard = CaptureGcGuard::new(py);
    for name in [
        "_builder",
        "_builder_linear_blocks",
        "_builder_linear_objective",
        "_builder_quadratic_objective",
        "_parameters",
        "_atan2_preconditions",
        "_piecewise_domains",
        "_ro_sign_preconditions",
        "_simplex_lowerings",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
    ] {
        if let Some(value) = reader.optional(model, name)? {
            if !value.is_none() && (!value.is_exact_instance_of::<PyList>() || value.len()? != 0) {
                return Err(exact_error(Refusal::Source));
            }
        }
    }
    let vars_obj = reader.field(model, "_variables")?;
    let rows_obj = reader.field(model, "_constraints")?;
    if !vars_obj.is_exact_instance_of::<PyList>() || !rows_obj.is_exact_instance_of::<PyList>() {
        return Err(exact_error(Refusal::Source));
    }
    let n_vars = vars_obj.len()?;
    let n_rows = rows_obj.len()?;
    if n_vars > 16_384 || n_rows > 16_384 {
        return Err(exact_error(Refusal::Budget));
    }
    reader.reserve(0, 0, (n_vars + n_rows) * 128)?;
    let py_vars: Vec<Bound<'_, PyAny>> = vars_obj.extract()?;
    let py_rows: Vec<Bound<'_, PyAny>> = rows_obj.extract()?;
    let mut pins = vec![model.clone().unbind()];
    let mut stamp = Vec::new();
    stamp_usize(&mut stamp, model.as_ptr() as usize);
    stamp_usize(&mut stamp, py_vars.len());
    let mut arena = ExprArena::new();
    let mut variables = Vec::new();
    let mut variable_names = HashSet::new();
    let mut memo: HashMap<usize, ExprId> = HashMap::new();
    for (j, v) in py_vars.iter().enumerate() {
        reader.poll()?;
        reader.reserve(1, 0, 4096)?;
        if !v.get_type().is(&classes["Variable"]) || !reader.field(v, "model")?.is(model) {
            return Err(exact_error(Refusal::Source));
        }
        let shape = reader.field(v, "_shape")?;
        if !shape.is_exact_instance_of::<PyTuple>() || shape.len()? != 0 {
            return Err(exact_error(Refusal::Source));
        }
        let size_obj = reader.field(v, "_size")?;
        let index_obj = reader.field(v, "_index")?;
        if !size_obj.is_exact_instance_of::<pyo3::types::PyInt>()
            || !index_obj.is_exact_instance_of::<pyo3::types::PyInt>()
        {
            return Err(exact_error(Refusal::Source));
        }
        let size: usize = size_obj
            .extract()
            .map_err(|_| exact_error(Refusal::Source))?;
        let index: usize = index_obj
            .extract()
            .map_err(|_| exact_error(Refusal::Source))?;
        if size != 1 || index != j {
            return Err(exact_error(Refusal::Source));
        }
        let name = source_string(&reader.field(v, "name")?)?;
        if !variable_names.insert(name.clone()) {
            return Err(exact_error(Refusal::Source));
        }
        let vt = reader.field(v, "var_type")?;
        if !vt.get_type().is(&classes["VarType"]) {
            return Err(exact_error(Refusal::Source));
        }
        let (var_type, type_name) = if vt.is(continuous_member) {
            (VarType::Continuous, "continuous")
        } else if vt.is(binary_member) {
            (VarType::Binary, "binary")
        } else if vt.is(integer_member) {
            (VarType::Integer, "integer")
        } else {
            return Err(exact_error(Refusal::Source));
        };
        let lo_obj = reader.field(v, "_lb")?;
        let hi_obj = reader.field(v, "_ub")?;
        let lo = exact_scalar_buffer(&lo_obj, &array_type, false)?;
        let hi = exact_scalar_buffer(&hi_obj, &array_type, false)?;
        // Python Model treats default-magnitude finite sides as open. This
        // adapter does not reinterpret those stored bytes as finite proof
        // domains. Keep a conservative qualified range; real infinities remain
        // supported metadata and no source bound is rewritten.
        const FINITE_BOUND_LIMIT: f64 = 1.0e19;
        if [lo, hi]
            .iter()
            .any(|bound| bound.is_finite() && bound.abs() >= FINITE_BOUND_LIMIT)
        {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "exact-affine:SourceRefusal:finite scalar bounds with absolute value >= 1e19 are outside the qualified capture range; use explicit infinity for an open side",
            ));
        }
        stamp_usize(&mut stamp, v.as_ptr() as usize);
        stamp_string(&mut stamp, &name);
        stamp_string(&mut stamp, &type_name);
        stamp.extend_from_slice(&lo.to_bits().to_le_bytes());
        stamp.extend_from_slice(&hi.to_bits().to_le_bytes());
        let root = arena.add(ExprNode::Variable {
            name: name.clone(),
            index: j,
            size: 1,
            shape: Vec::new(),
        });
        if memo.insert(v.as_ptr() as usize, root).is_some() {
            return Err(exact_error(Refusal::Source));
        }
        variables.push(VarInfo {
            name,
            var_type,
            offset: j,
            size: 1,
            shape: Vec::new(),
            lb: vec![lo],
            ub: vec![hi],
        });
        pins.extend([v.clone().unbind(), lo_obj.unbind(), hi_obj.unbind()]);
    }
    let objective = reader.field(model, "_objective")?;
    if !objective.get_type().is(&classes["Objective"]) {
        return Err(exact_error(Refusal::Source));
    }
    let obj_expr = reader.field(&objective, "expression")?;
    let sense = reader.field(&objective, "sense")?;
    if !sense.get_type().is(&classes["ObjectiveSense"]) {
        return Err(exact_error(Refusal::Source));
    }
    let (objective_sense, sense_name) = if sense.is(minimize_member) {
        (ObjectiveSense::Minimize, "minimize")
    } else if sense.is(maximize_member) {
        (ObjectiveSense::Maximize, "maximize")
    } else {
        return Err(exact_error(Refusal::Source));
    };
    stamp_usize(&mut stamp, objective.as_ptr() as usize);
    stamp_string(&mut stamp, &sense_name);
    let mut roots = vec![obj_expr];
    let mut row_meta = Vec::new();
    stamp_usize(&mut stamp, py_rows.len());
    for row in &py_rows {
        reader.poll()?;
        reader.reserve(1, 0, 4096)?;
        if !row.get_type().is(&classes["Constraint"]) {
            return Err(exact_error(Refusal::Source));
        }
        let body = reader.field(row, "body")?;
        let sense = source_string(&reader.field(row, "sense")?)?;
        let sense_enum = match sense.as_str() {
            "<=" => ConstraintSense::Le,
            "==" => ConstraintSense::Eq,
            ">=" => ConstraintSense::Ge,
            _ => return Err(exact_error(Refusal::Source)),
        };
        let rhs_obj = reader.field(row, "rhs")?;
        if !rhs_obj.is_exact_instance_of::<pyo3::types::PyFloat>()
            && !rhs_obj.is_exact_instance_of::<pyo3::types::PyInt>()
        {
            return Err(exact_error(Refusal::Source));
        }
        let rhs: f64 = if rhs_obj.is_exact_instance_of::<pyo3::types::PyInt>() {
            let integer: i64 = rhs_obj
                .extract()
                .map_err(|_| exact_error(Refusal::Arithmetic))?;
            let value = integer as f64;
            if value as i128 != integer as i128 {
                return Err(exact_error(Refusal::Export));
            }
            stamp.push(1);
            value
        } else {
            stamp.push(0);
            rhs_obj.extract()?
        };
        if !rhs.is_finite() {
            return Err(exact_error(Refusal::Source));
        }
        if reader
            .optional(row, "_name_family")?
            .is_some_and(|v| !v.is_none())
        {
            return Err(exact_error(Refusal::Source));
        }
        let name = match reader.optional(row, "_name")? {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(source_string(&v)?),
        };
        stamp_usize(&mut stamp, row.as_ptr() as usize);
        stamp_string(&mut stamp, &sense);
        stamp.extend_from_slice(&rhs.to_bits().to_le_bytes());
        stamp.push(u8::from(name.is_some()));
        stamp_string(&mut stamp, name.as_deref().unwrap_or(""));
        roots.push(body);
        row_meta.push((sense_enum, rhs, name));
        pins.push(row.clone().unbind());
    }
    pins.push(objective.unbind());
    enum Pending {
        Binary(BinOp),
        Unary(UnOp),
        Function(MathFunc),
        Sum,
    }
    enum Task<'py> {
        Visit(Bound<'py, PyAny>, usize),
        Build(Bound<'py, PyAny>, Pending, Vec<Bound<'py, PyAny>>),
    }
    // The per-edge envelope includes both child-reference copies, ExprIds,
    // stamp addresses and cumulative task-stack growth. The node envelope
    // additionally includes arena/memo/active/dictionary/pin/stamp growth and
    // all <=256-byte names. See native capacity inventory for the bounds.
    if std::mem::size_of::<Task<'_>>() > 64
        || std::mem::size_of::<ExprNode>() > 128
        || std::mem::size_of::<VarInfo>() > 128
        || std::mem::size_of::<ConstraintRepr>() > 64
    {
        return Err(exact_error(Refusal::Budget));
    }
    let mut active = HashSet::new();
    let mut edges = 0usize;
    let mut source_roots = Vec::new();
    let mut task_capacities = 0;
    for root in &roots {
        let mut tasks = vec![Task::Visit(root.clone(), 0)];
        while let Some(task) = tasks.pop() {
            reader.poll()?;
            match task {
                Task::Visit(node, depth) => {
                    let key = node.as_ptr() as usize;
                    if memo.contains_key(&key) {
                        continue;
                    }
                    if depth > 1024 || memo.len() + active.len() >= 16_384 {
                        return Err(exact_error(Refusal::Budget));
                    }
                    reader.reserve(1, 0, 4096)?;
                    if !active.insert(key) {
                        return Err(exact_error(Refusal::Source));
                    }
                    stamp_usize(&mut stamp, key);
                    let cls = node.get_type();
                    if cls.is(&classes["Constant"]) {
                        let value_obj = reader.field(&node, "_value")?;
                        let value = exact_scalar_buffer(&value_obj, &array_type, true)?;
                        stamp_string(&mut stamp, "constant");
                        stamp.extend_from_slice(&value.to_bits().to_le_bytes());
                        let id = arena.add(ExprNode::Constant(value));
                        memo.insert(key, id);
                        active.remove(&key);
                        pins.extend([node.unbind(), value_obj.unbind()]);
                        continue;
                    }
                    let (pending, children) = if cls.is(&classes["BinaryOp"]) {
                        let op = source_string(&reader.field(&node, "op")?)?;
                        stamp_string(&mut stamp, &op);
                        reader.reserve(0, 2, 2 * 512)?;
                        (
                            Pending::Binary(parse_binop(&op)?),
                            vec![reader.field(&node, "left")?, reader.field(&node, "right")?],
                        )
                    } else if cls.is(&classes["UnaryOp"]) {
                        let op = source_string(&reader.field(&node, "op")?)?;
                        stamp_string(&mut stamp, &op);
                        let op = match op.as_str() {
                            "neg" => UnOp::Neg,
                            "abs" => UnOp::Abs,
                            _ => return Err(exact_error(Refusal::Source)),
                        };
                        reader.reserve(0, 1, 512)?;
                        (Pending::Unary(op), vec![reader.field(&node, "operand")?])
                    } else if cls.is(&classes["FunctionCall"]) {
                        let func = source_string(&reader.field(&node, "func_name")?)?;
                        stamp_string(&mut stamp, &func);
                        let args = reader.field(&node, "args")?;
                        if !args.is_exact_instance_of::<PyTuple>() {
                            return Err(exact_error(Refusal::Source));
                        }
                        let n = args.len()?;
                        if n > 65_536 - edges {
                            return Err(exact_error(Refusal::Budget));
                        }
                        reader.reserve(0, n, n * 512)?;
                        (
                            Pending::Function(parse_math_func(&func)?),
                            args.extract::<Vec<_>>()?,
                        )
                    } else if cls.is(&classes["SumOverExpression"]) {
                        stamp_string(&mut stamp, "sum_over");
                        let terms = reader.field(&node, "terms")?;
                        if !terms.is_exact_instance_of::<PyList>()
                            && !terms.is_exact_instance_of::<PyTuple>()
                        {
                            return Err(exact_error(Refusal::Source));
                        }
                        let n = terms.len()?;
                        if n > 65_536 - edges {
                            return Err(exact_error(Refusal::Budget));
                        }
                        reader.reserve(0, n, n * 512)?;
                        (Pending::Sum, terms.extract::<Vec<_>>()?)
                    } else {
                        return Err(exact_error(Refusal::Source));
                    };
                    if children.len() > 65_536 - edges {
                        return Err(exact_error(Refusal::Budget));
                    }
                    edges += children.len();
                    stamp_usize(&mut stamp, children.len());
                    for child in &children {
                        stamp_usize(&mut stamp, child.as_ptr() as usize);
                    }
                    tasks.push(Task::Build(node, pending, children.clone()));
                    tasks.extend(
                        children
                            .into_iter()
                            .rev()
                            .map(|c| Task::Visit(c, depth + 1)),
                    );
                }
                Task::Build(node, pending, children) => {
                    let kids: Vec<ExprId> = children
                        .iter()
                        .map(|c| {
                            memo.get(&(c.as_ptr() as usize))
                                .copied()
                                .ok_or_else(|| exact_error(Refusal::Source))
                        })
                        .collect::<PyResult<_>>()?;
                    let expr = match pending {
                        Pending::Binary(op) => ExprNode::BinaryOp {
                            op,
                            left: kids[0],
                            right: kids[1],
                        },
                        Pending::Unary(op) => ExprNode::UnaryOp {
                            op,
                            operand: kids[0],
                        },
                        Pending::Function(func) => {
                            if func == MathFunc::Centropy && kids.len() != 2 {
                                return Err(exact_error(Refusal::Source));
                            }
                            ExprNode::FunctionCall { func, args: kids }
                        }
                        Pending::Sum => ExprNode::SumOver { terms: kids },
                    };
                    let key = node.as_ptr() as usize;
                    let id = arena.add(expr);
                    memo.insert(key, id);
                    active.remove(&key);
                    pins.push(node.unbind());
                }
            }
            if stamp.len() > 32 * 1024 * 1024 {
                return Err(exact_error(Refusal::Budget));
            }
        }
        task_capacities += tasks.capacity();
        source_roots.push(
            *memo
                .get(&(root.as_ptr() as usize))
                .ok_or_else(|| exact_error(Refusal::Source))?,
        );
        stamp_usize(&mut stamp, root.as_ptr() as usize);
    }
    let mut operand_capacity = 0;
    for i in 0..arena.len() {
        match arena.get(ExprId(i)) {
            ExprNode::SumOver { terms } | ExprNode::FunctionCall { args: terms, .. } => {
                operand_capacity += terms.capacity()
            }
            _ => {}
        }
    }
    let mut capacities = [
        classes.capacity(),
        reader.dictionaries.capacity(),
        py_vars.capacity(),
        py_rows.capacity(),
        pins.capacity(),
        stamp.capacity(),
        variables.capacity(),
        variable_names.capacity(),
        memo.capacity(),
        active.capacity(),
        roots.capacity(),
        row_meta.capacity(),
        source_roots.capacity(),
        0,
        arena.node_capacity(),
        operand_capacity,
        task_capacities,
        std::mem::size_of::<Task<'_>>(),
        reader.charge.payload,
        reader.charge.nodes,
        reader.charge.edges,
    ];
    let constraints = row_meta
        .into_iter()
        .zip(source_roots.iter().skip(1))
        .map(|((sense, rhs, name), &body)| ConstraintRepr {
            body,
            sense,
            rhs,
            name,
        })
        .collect();
    let inner = ModelRepr {
        arena,
        objective: source_roots[0],
        objective_sense,
        constraints,
        n_vars: variables.len(),
        variables,
    };
    reader.poll()?;
    let mut nodes: Vec<_> = memo.into_iter().map(|(k, v)| (k, v.0)).collect();
    nodes.sort_unstable();
    capacities[13] = nodes.capacity();
    Ok(ScalarCapture {
        inner,
        pins,
        stamp,
        nodes,
        charge: reader.charge,
        capacities,
    })
}
fn capture_scalar_model(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    deadline: Option<std::time::Instant>,
) -> PyResult<PyModelRepr> {
    let capture = capture_scalar_source(py, model, deadline, None, None)?;
    // Precheck the initial detached source/context reservation together with
    // capture before Context::new clones source or allocates memo storage.
    let context_payload = (capture.inner.arena.len()
        + capture.inner.variables.len()
        + capture.inner.constraints.len())
    .checked_mul(128)
    .ok_or_else(|| exact_error(Refusal::Budget))?;
    if context_payload > 32 * 1024 * 1024 - capture.charge.payload {
        return Err(exact_error(Refusal::Budget));
    }
    let context = Context::new_with_capture(
        &capture.inner,
        deadline,
        capture.charge.nodes,
        capture.charge.edges,
        capture.charge.payload,
    )
    .map_err(exact_error)?;
    let exact = OnceLock::new();
    let _ = exact.set(Ok(std::sync::Arc::new(std::sync::Mutex::new(context))));
    Ok(PyModelRepr {
        inner: capture.inner,
        exact,
        canonical: OnceLock::new(),
        is_canonical: false,
        source_pins: capture.pins,
        source_stamp: Some(capture.stamp),
        source_nodes: capture.nodes,
        source_capture_capacities: Some(capture.capacities),
        label_owner: OnceLock::new(), label_final_cost:OnceLock::new(),
        complementarities: Vec::new(),
        n_builder_constraints: 0,
        initial_point: Vec::new(),
        suffixes: Vec::new(),
    })
}

fn parse_binop(s: &str) -> PyResult<BinOp> {
    Ok(match s {
        "+" => BinOp::Add,
        "-" => BinOp::Sub,
        "*" => BinOp::Mul,
        "/" => BinOp::Div,
        "**" => BinOp::Pow,
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown BinOp: {s}"
            )))
        }
    })
}

fn parse_math_func(func_str: &str) -> PyResult<MathFunc> {
    Ok(match func_str {
        "exp" => MathFunc::Exp,
        "log" => MathFunc::Log,
        "log2" => MathFunc::Log2,
        "log10" => MathFunc::Log10,
        "sqrt" => MathFunc::Sqrt,
        "sin" => MathFunc::Sin,
        "cos" => MathFunc::Cos,
        "tan" => MathFunc::Tan,
        "atan" => MathFunc::Atan,
        "sinh" => MathFunc::Sinh,
        "cosh" => MathFunc::Cosh,
        "asin" => MathFunc::Asin,
        "acos" => MathFunc::Acos,
        "tanh" => MathFunc::Tanh,
        "abs" => MathFunc::Abs,
        "sign" => MathFunc::Sign,
        "min" => MathFunc::Min,
        "max" => MathFunc::Max,
        "prod" => MathFunc::Prod,
        "norm2" => MathFunc::Norm2,
        "asinh" => MathFunc::Asinh,
        "acosh" => MathFunc::Acosh,
        "atanh" => MathFunc::Atanh,
        "erf" => MathFunc::Erf,
        "log1p" => MathFunc::Log1p,
        "sigmoid" => MathFunc::Sigmoid,
        "softplus" => MathFunc::Softplus,
        "entropy" => MathFunc::Entropy,
        "centropy" => MathFunc::Centropy,
        "norm1" => MathFunc::Norm1,
        "norminf" => MathFunc::NormInf,
        // General integer-order p-norm "norm{p}" (p != 1, 2, inf).
        other if other.starts_with("norm") => match other["norm".len()..].parse::<u32>() {
            Ok(p) if p >= 1 => MathFunc::NormP(p),
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown MathFunc: {func_str}"
                )));
            }
        },
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown MathFunc: {func_str}"
            )));
        }
    })
}

// ─────────────────────────────────────────────────────────────
// PyModelBuilder — fast construction without Python expression objects
// ─────────────────────────────────────────────────────────────

/// Fast model builder that constructs the Rust ExprArena directly,
/// bypassing Python expression objects for linear/quadratic models.
#[pyclass]
pub struct PyModelBuilder {
    inner: ModelBuilder,
}

#[pymethods]
impl PyModelBuilder {
    /// Create a new empty model builder.
    #[new]
    fn new() -> Self {
        Self {
            inner: ModelBuilder::new(),
        }
    }

    /// Register a variable block. Returns the block index.
    fn add_variable(
        &mut self,
        name: String,
        var_type: &str,
        shape: Vec<usize>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
    ) -> PyResult<usize> {
        let vt = match var_type {
            "continuous" => VarType::Continuous,
            "binary" => VarType::Binary,
            "integer" => VarType::Integer,
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown VarType: {var_type}"
                )));
            }
        };
        let lb_vec: Vec<f64> = lb.as_array().iter().copied().collect();
        let ub_vec: Vec<f64> = ub.as_array().iter().copied().collect();
        Ok(self.inner.add_variable(name, vt, shape, lb_vec, ub_vec))
    }

    /// Add linear constraints from CSR sparse data.
    ///
    /// Parameters:
    ///   indptr — CSR row pointers (int64)
    ///   indices — CSR column indices (int64)
    ///   data — CSR nonzero values (float64)
    ///   var_idx — Variable block index
    ///   sense — "<=" / "==" / ">="
    ///   rhs — Right-hand side vector (float64)
    ///   name_prefix — Optional name prefix
    #[pyo3(signature = (indptr, indices, data, var_idx, sense, rhs, name_prefix=None))]
    fn add_linear_constraints(
        &mut self,
        indptr: numpy::PyReadonlyArray1<i64>,
        indices: numpy::PyReadonlyArray1<i64>,
        data: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        sense: &str,
        rhs: numpy::PyReadonlyArray1<f64>,
        name_prefix: Option<String>,
    ) -> PyResult<()> {
        let cs = parse_constraint_sense(sense)?;

        let indptr_usize: Vec<usize> = indptr.as_array().iter().map(|&v| v as usize).collect();
        let indices_usize: Vec<usize> = indices.as_array().iter().map(|&v| v as usize).collect();
        let data_slice: Vec<f64> = data.as_array().iter().copied().collect();
        let rhs_slice: Vec<f64> = rhs.as_array().iter().copied().collect();

        self.inner.add_linear_constraints_csr(
            &indptr_usize,
            &indices_usize,
            &data_slice,
            var_idx,
            cs,
            &rhs_slice,
            name_prefix.as_deref(),
        );
        Ok(())
    }

    /// Set a linear objective: c'x + constant.
    #[pyo3(signature = (c, var_idx, constant=0.0, sense="minimize"))]
    fn set_linear_objective(
        &mut self,
        c: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        constant: f64,
        sense: &str,
    ) -> PyResult<()> {
        let os = parse_objective_sense(sense)?;
        let c_vec: Vec<f64> = c.as_array().iter().copied().collect();
        self.inner
            .set_linear_objective(&c_vec, var_idx, constant, os);
        Ok(())
    }

    /// Set a quadratic objective: 0.5 x'Qx + c'x + constant.
    ///
    /// Q is provided in CSR format.
    #[pyo3(signature = (q_indptr, q_indices, q_data, c, var_idx, constant=0.0, sense="minimize"))]
    fn set_quadratic_objective(
        &mut self,
        q_indptr: numpy::PyReadonlyArray1<i64>,
        q_indices: numpy::PyReadonlyArray1<i64>,
        q_data: numpy::PyReadonlyArray1<f64>,
        c: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        constant: f64,
        sense: &str,
    ) -> PyResult<()> {
        let os = parse_objective_sense(sense)?;
        let qi: Vec<usize> = q_indptr.as_array().iter().map(|&v| v as usize).collect();
        let qj: Vec<usize> = q_indices.as_array().iter().map(|&v| v as usize).collect();
        let qd: Vec<f64> = q_data.as_array().iter().copied().collect();
        let cv: Vec<f64> = c.as_array().iter().copied().collect();
        self.inner
            .set_quadratic_objective(&qi, &qj, &qd, &cv, var_idx, constant, os);
        Ok(())
    }

    /// Number of constraints built so far.
    #[getter]
    fn n_constraints(&self) -> usize {
        self.inner.constraints.len()
    }

    /// Number of nodes in the arena.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.arena.len()
    }
}

/// Parse a constraint sense string.
fn parse_constraint_sense(s: &str) -> PyResult<ConstraintSense> {
    match s {
        "<=" => Ok(ConstraintSense::Le),
        "==" => Ok(ConstraintSense::Eq),
        ">=" => Ok(ConstraintSense::Ge),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown constraint sense: '{s}'. Expected '<=', '==', or '>='."
        ))),
    }
}

/// Parse an objective sense string.
fn parse_objective_sense(s: &str) -> PyResult<ObjectiveSense> {
    match s {
        "minimize" => Ok(ObjectiveSense::Minimize),
        "maximize" => Ok(ObjectiveSense::Maximize),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown objective sense: '{s}'. Expected 'minimize' or 'maximize'."
        ))),
    }
}

/// Format a slice as a compact `start:stop:step` string with `None` rendered
/// as the empty string (matching Python's repr of `slice(None, None, None)`
/// when stringified to `:`).
fn format_slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> String {
    let s = |v: Option<isize>| match v {
        Some(i) => i.to_string(),
        None => String::new(),
    };
    if step.is_none() {
        format!("{}:{}", s(start), s(stop))
    } else {
        format!("{}:{}:{}", s(start), s(stop), s(step))
    }
}

/// Stable integer code for a `MathFunc`, in declaration order.
fn math_func_code(f: MathFunc) -> i32 {
    match f {
        MathFunc::Exp => 0,
        MathFunc::Log => 1,
        MathFunc::Log2 => 2,
        MathFunc::Log10 => 3,
        MathFunc::Sqrt => 4,
        MathFunc::Sin => 5,
        MathFunc::Cos => 6,
        MathFunc::Tan => 7,
        MathFunc::Atan => 8,
        MathFunc::Sinh => 9,
        MathFunc::Cosh => 10,
        MathFunc::Asin => 11,
        // 12-17: everything `.nl` can express that is NOT a plain
        // opcode-per-call. `Acos`/`Tanh`/`Abs` have opcodes (53/37/15);
        // `Log1p`/`Sigmoid`/`Softplus` are rewritten from existing ones,
        // exactly as `export/nl.py::_function_call_sequence` does.
        MathFunc::Acos => 12,
        MathFunc::Tanh => 13,
        MathFunc::Abs => 14,
        MathFunc::Log1p => 15,
        MathFunc::Sigmoid => 16,
        MathFunc::Softplus => 17,
        _ => 99,
    }
}

/// C-order flat slot for a pure-integer index into `shape`, else `None`.
///
/// Returns `None` for slices, ellipsis, negative or out-of-range indices and any
/// wrong-arity spec, so the caller emits `OP_UNSUPPORTED` rather than guessing a
/// slot -- a wrong slot silently aliases a different variable.
fn flat_slot(shape: &[usize], index: &IndexSpec) -> Option<usize> {
    let idxs: Vec<usize> = match index {
        IndexSpec::Scalar(i) => vec![*i],
        IndexSpec::Tuple(v) => v.clone(),
        IndexSpec::Multi(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                match e {
                    IndexElem::Scalar(i) => out.push(*i),
                    _ => return None,
                }
            }
            out
        }
    };
    if shape.is_empty() {
        return if idxs.is_empty() { Some(0) } else { None };
    }
    if idxs.len() != shape.len() {
        return None;
    }
    let mut flat = 0usize;
    for (i, d) in idxs.iter().zip(shape.iter()) {
        if *i >= *d {
            return None;
        }
        flat = flat * *d + *i;
    }
    Some(flat)
}
