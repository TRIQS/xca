
// C.f. https://numpy.org/doc/1.21/reference/c-api/array.html#importing-the-api
#define PY_ARRAY_UNIQUE_SYMBOL _cpp2py_ARRAY_API
#ifndef CLAIR_C2PY_WRAP_GEN
#ifdef __clang__
// #pragma clang diagnostic ignored "-W#warnings"
#endif
#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wcast-function-type"
#pragma GCC diagnostic ignored "-Wcpp"
#endif

#define C2PY_VERSION_MAJOR 1
#define C2PY_VERSION_MINOR 0

#include <c2py/c2py.hpp>
#include <c2py/version_check.hpp>

using c2py::operator""_a;

// ==================== enums =====================

// ==================== module classes =====================

// --------- class _c2py_cls_cee1b83c -----------
using _c2py_cls_cee1b83c                                            = fastdiagram;
template <> constexpr bool c2py::is_wrapped<_c2py_cls_cee1b83c>     = true;
template <> inline constexpr auto c2py::tp_name<_c2py_cls_cee1b83c> = "triqs_xca.impurity.Fastdiagram";
static const auto _c2py_init_d483adea                               = c2py::dispatcher_c_kw_t{c2py::c_constructor<
   _c2py_cls_cee1b83c, double, double, cppdlr::imtime_ops,
   nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>,
   nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>(
   "beta", "lambda", "itops", "F", "F_dag")};
template <> constexpr initproc c2py::tp_init<_c2py_cls_cee1b83c>    = c2py::pyfkw_constructor<_c2py_init_d483adea>;
template <>
const std::string c2py::tp_ctor_doc<_c2py_cls_cee1b83c> = _c2py_init_d483adea.doc(
   R"DOC(
Constructor for fastdiagram, construct itops and diagram topology matrices

Parameters
----------
beta : {par_0}
   inverse temperature
lambda : {par_1}
   DLR cutoff parameter
itops : {par_2}
   CPPDLR imaginary time operations object
F : {par_3}
   impurity annihilation operator in pseudo-particle space, of size n*N*N
F_dag : {par_4}
   impurity creation operator in pseudo-particle space, of size n*N*N
)DOC",
   {{c2py::python_typename<double>()},
    {c2py::python_typename<double>()},
    {c2py::python_typename<cppdlr::imtime_ops>()},
    {c2py::python_typename<
       nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()},
    {c2py::python_typename<
       nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()}});
// G_calc
static auto const _c2py_fun_25bc73e3 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Gt,
      std::string order) -> decltype(auto) { return self.G_calc(Gt, order); },
   "self", "Gt", "order")};

// G_calc_group
static auto const _c2py_fun_e943ecc7 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Gt,
      nda::basic_array<int, 2, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> D,
      nda::basic_array<int, 1, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> diagramindex)
      -> decltype(auto) { return self.G_calc_group(Gt, D, diagramindex); },
   "self", "Gt", "D", "diagramindex")};

// Sigma_calc
static auto const _c2py_fun_2e010369 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Gt,
      std::string order) -> decltype(auto) { return self.Sigma_calc(Gt, order); },
   "self", "Gt", "order")};

// Sigma_calc_group
static auto const _c2py_fun_0748c955 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Gt,
      nda::basic_array<int, 2, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> D,
      nda::basic_array<int, 1, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> diagramindex)
      -> decltype(auto) { return self.Sigma_calc_group(Gt, D, diagramindex); },
   "self", "Gt", "D", "diagramindex")};

// copy_aaa_result
static auto const _c2py_fun_ddd1b539 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<double, 1, nda::C_layout, 'V', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> pol0,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> weights0)
      -> decltype(auto) { return self.copy_aaa_result(pol0, weights0); },
   "self", "pol0", "weights0")};

// free_greens
static auto const _c2py_fun_d32aac8b = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self, double beta,
      nda::basic_array<std::complex<double>, 2, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> H_S,
      double mu, bool time_order) -> decltype(auto) { return self.free_greens(beta, H_S, mu, time_order); },
   "self", "beta", "H_S", "mu"_a = 0.0, "time_order"_a = false)};

// free_greens_ppsc
static auto const _c2py_fun_e6f0e59a = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self, double beta,
      nda::basic_array<std::complex<double>, 2, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> H_S)
      -> decltype(auto) { return self.free_greens_ppsc(beta, H_S); },
   "self", "beta", "H_S")};

// get_it_actual
static auto const _c2py_fun_e682942b =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_cee1b83c &self) -> decltype(auto) { return self.get_it_actual(); }, "self")};

// hyb_decomposition
static auto const _c2py_fun_2024862f = c2py::dispatcher_f_kw_t{
   c2py::cmethod([](_c2py_cls_cee1b83c &self, bool poledlrflag, double eps) -> decltype(auto) { return self.hyb_decomposition(poledlrflag, eps); },
                 "self", "poledlrflag"_a = true, "eps"_a = 0.0)};

// hyb_init
static auto const _c2py_fun_1b5a236e = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Deltat0,
      bool poledlrflag) -> decltype(auto) { return self.hyb_init(Deltat0, poledlrflag); },
   "self", "Deltat0", "poledlrflag"_a = true)};

// number_of_diagrams
static auto const _c2py_fun_4fdfff5e =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_cee1b83c &self, int m) -> decltype(auto) { return self.number_of_diagrams(m); }, "self", "m")};

// partition_function
static auto const _c2py_fun_f21350a3 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self,
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> Gt)
      -> decltype(auto) { return self.partition_function(Gt); },
   "self", "Gt")};

// time_ordered_dyson
static auto const _c2py_fun_bab3fea1 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_cee1b83c &self, double beta,
      nda::basic_array<std::complex<double>, 2, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> H_S,
      double eta_0,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>
         Sigma_t) -> decltype(auto) { return self.time_ordered_dyson(beta, H_S, eta_0, Sigma_t); },
   "self", "beta", "H_S", "eta_0", "Sigma_t")};

static const auto _c2py_doc_25bc73e3 = _c2py_fun_25bc73e3.doc(
   R"DOC(
Compute impurity Green's function diagram of certain order, given pseudo-particle Green's function G(t)

Parameters
----------
Gt : {par_0}
   pseudo-particle Green's function G(t), of size r*N*N
order : {par_1}
   diagram order: "NCA", "OCA" or "TCA"

Returns
-------
{ret_0}
   impurity Green's function diagram, r*n*n
)DOC",
   {{c2py::python_typename<
       nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()},
    {c2py::python_typename<std::string>()}},
   {c2py::python_typename<
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()});
static const auto _c2py_doc_e943ecc7 = _c2py_fun_e943ecc7.doc(R"DOC()DOC");
static const auto _c2py_doc_2e010369 = _c2py_fun_2e010369.doc(
   R"DOC(
Compute pseudo-particle self energy diagram of certain order, given pseudo-particle Green's function G(t)

Parameters
----------
Gt : {par_0}
   pseudo-particle Green's function G(t), of size r*N*N
order : {par_1}
   diagram order: "NCA", "OCA" or "TCA"

Returns
-------
{ret_0}
   pseudo-particle self energy diagram, r*N*N
)DOC",
   {{c2py::python_typename<
       nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()},
    {c2py::python_typename<std::string>()}},
   {c2py::python_typename<
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()});
static const auto _c2py_doc_0748c955 = _c2py_fun_0748c955.doc(R"DOC()DOC");
static const auto _c2py_doc_ddd1b539 = _c2py_fun_ddd1b539.doc(R"DOC()DOC");
static const auto _c2py_doc_d32aac8b = _c2py_fun_d32aac8b.doc(R"DOC(
free green's function, wrapped from free_gf of cppdlr
)DOC");
static const auto _c2py_doc_e6f0e59a = _c2py_fun_e6f0e59a.doc(R"DOC(
free pseudo-particle green's function, wrapped from free_gf_ppsc
)DOC");
static const auto _c2py_doc_e682942b = _c2py_fun_e682942b.doc(R"DOC()DOC");
static const auto _c2py_doc_2024862f = _c2py_fun_2024862f.doc(R"DOC(
calculate decomposition and reflection of hybridization Deltat

Parameters
----------
poledlrflag : {par_0}
   flag for whether to use dlr for pole expansion. True for using dlr. False has not been implemented yet.
eps : {par_1}
   SVD truncation threshold
)DOC",
                                                              {{c2py::python_typename<bool>()}, {c2py::python_typename<double>()}});
static const auto _c2py_doc_1b5a236e = _c2py_fun_1b5a236e.doc(R"DOC()DOC");
static const auto _c2py_doc_4fdfff5e = _c2py_fun_4fdfff5e.doc(R"DOC()DOC");
static const auto _c2py_doc_f21350a3 = _c2py_fun_f21350a3.doc(R"DOC()DOC");
static const auto _c2py_doc_bab3fea1 = _c2py_fun_bab3fea1.doc(R"DOC()DOC");

// ----- Method table ----
// clang-format off
template <> PyMethodDef c2py::tp_methods<_c2py_cls_cee1b83c>[] = {
   PMDF("G_calc", 25bc73e3),
   PMDF("G_calc_group", e943ecc7),
   PMDF("Sigma_calc", 2e010369),
   PMDF("Sigma_calc_group", 0748c955),
   PMDF("copy_aaa_result", ddd1b539),
   PMDF("free_greens", d32aac8b),
   PMDF("free_greens_ppsc", e6f0e59a),
   PMDF("get_it_actual", e682942b),
   PMDF("hyb_decomposition", 2024862f),
   PMDF("hyb_init", 1b5a236e),
   PMDF("number_of_diagrams", 4fdfff5e),
   PMDF("partition_function", f21350a3),
   PMDF("time_ordered_dyson", bab3fea1),
   {nullptr, nullptr, 0, nullptr} // Sentinel
};
// clang-format on

constexpr auto _c2py_doc_member_cd942b86 = R"DOC()DOC";
constexpr auto _c2py_doc_member_5438ad08 = R"DOC()DOC";
constexpr auto _c2py_doc_member_819c5040 = R"DOC()DOC";

// ----- Member and property table ----

template <>
constinit PyGetSetDef c2py::tp_getset<_c2py_cls_cee1b83c>[] = {
   c2py::getsetdef_from_member<&_c2py_cls_cee1b83c::Deltaiw, _c2py_cls_cee1b83c>("Deltaiw", _c2py_doc_member_cd942b86),
   c2py::getsetdef_from_member<&_c2py_cls_cee1b83c::Deltaiw_reflect, _c2py_cls_cee1b83c>("Deltaiw_reflect", _c2py_doc_member_5438ad08),
   c2py::getsetdef_from_member<&_c2py_cls_cee1b83c::dlr_if_dense, _c2py_cls_cee1b83c>("dlr_if_dense", _c2py_doc_member_819c5040),

   {nullptr, nullptr, nullptr, nullptr, nullptr}};

template <>
const std::string c2py::tp_doc<_c2py_cls_cee1b83c> =
   R"DOC(Class responsible for fast diagram calculation of a given impurity problem using hybridization expansion.)DOC"
   + std::string{"\n\n----------\n\n"} + c2py::tp_ctor_doc<_c2py_cls_cee1b83c>;

// ==================== module functions ====================

//--------------------- module function table  -----------------------------

// clang-format off
static PyMethodDef module_methods[] = {
   {nullptr, nullptr, 0, nullptr}  // Sentinel
};
// clang-format on

//--------------------- module struct & init error definition ------------

//// module doc directly in the code or "" if not present...
/// Or mandatory ?
static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT,
                                        "impurity",        /* name of module */
                                        R"RAWDOC()RAWDOC", /* module documentation, may be NULL */
                                        -1, /* size of per-interpreter state of the module, or -1 if the module keeps state in global variables. */
                                        module_methods,
                                        NULL,
                                        NULL,
                                        NULL,
                                        NULL};

//--------------------- module init function -----------------------------

extern "C" __attribute__((visibility("default"))) PyObject *PyInit_impurity() {

  if (not c2py::check_python_version("impurity")) return NULL;

  // import numpy iff 'numpy/arrayobject.h' included
#ifdef Py_ARRAYOBJECT_H
  import_array();
#endif

  PyObject *m;

  if (PyType_Ready(&c2py::wrap_pytype<_c2py_cls_cee1b83c>) < 0) return NULL;

  m = PyModule_Create(&module_def);
  if (m == NULL) return NULL;

  if (not c2py::register_internal_types()) return NULL;
#define _add_type(T, N)                                                                                                                              \
  if (not c2py::add_type_object_to_main<T>(N, m)) return NULL
  _add_type(_c2py_cls_cee1b83c, "Fastdiagram");
#undef _add_type

  return m;
}
#endif
// CLAIR_WRAP_GEN
