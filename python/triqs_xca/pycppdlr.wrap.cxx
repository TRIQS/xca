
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
#include <c2py/serialization/h5.hpp>

using c2py::operator""_a;

// ==================== enums =====================

// ==================== module classes =====================

// --------- class _c2py_cls_13aa2484 -----------
using _c2py_cls_13aa2484                                            = cppdlr::imtime_ops;
template <> constexpr bool c2py::is_wrapped<_c2py_cls_13aa2484>     = true;
template <> inline constexpr auto c2py::tp_name<_c2py_cls_13aa2484> = "triqs_xca.pycppdlr.ImTimeOps";
static const auto _c2py_init_33031c3c                               = c2py::dispatcher_c_kw_t{
   c2py::c_constructor<
      _c2py_cls_13aa2484, double,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>, bool>(
      "lambda", "dlr_rf", "symmetrize"),
   c2py::c_constructor<
      _c2py_cls_13aa2484, double,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>(
      "lambda", "dlr_rf"),
   c2py::c_constructor<
      _c2py_cls_13aa2484, double,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const double, 2, nda::C_stride_layout, 'M', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const double, 2, nda::C_stride_layout, 'M', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const int, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>(
      "lambda", "dlr_rf", "dlr_it", "cf2it", "it2cf_lu", "it2cf_piv"),
   c2py::c_constructor<_c2py_cls_13aa2484>()};
template <> constexpr initproc c2py::tp_init<_c2py_cls_13aa2484>    = c2py::pyfkw_constructor<_c2py_init_33031c3c>;
template <> const std::string c2py::tp_ctor_doc<_c2py_cls_13aa2484> = _c2py_init_33031c3c.doc(R"DOC()DOC");
// build_evalvec
static auto const _c2py_fun_e80ef343 = c2py::dispatcher_f_kw_t{
   c2py::cmethod([](_c2py_cls_13aa2484 const &self, double t) -> decltype(auto) { return self.build_evalvec(t); }, "self", "t")};

// coefs2eval
static auto const _c2py_fun_f1394f42 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_13aa2484 const &self,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &gc,
      double t) -> decltype(auto) {
     return self.template coefs2eval<nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<>>>,
                                     std::complex<double>>(gc, t);
   },
   "self", "gc", "t")};

// coefs2vals
static auto const _c2py_fun_15748ef8 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_13aa2484 const &self,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &gc)
      -> decltype(auto) {
     return self.template coefs2vals<nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<>>>,
                                     std::complex<double>>(gc);
   },
   "self", "gc")};

// convolve
static auto const _c2py_fun_e22d0e54 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_13aa2484 const &self, double beta,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &fc,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &gc,
      bool time_order) -> decltype(auto) {
     return self.template convolve<nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<>>>,
                                   std::complex<double>>(beta, fc, gc, time_order);
   },
   "self", "beta", "fc", "gc", "time_order"_a = false)};

// convolve_init
static auto const _c2py_fun_8780216f =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.convolve_init(); }, "self")};

// get_cf2it
static auto const _c2py_fun_0986d453 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_cf2it(); }, "self")};

// get_ipmat
static auto const _c2py_fun_24b05ca2 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_ipmat(); }, "self")};

// get_it2cf_lu
static auto const _c2py_fun_80b3605b =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_it2cf_lu(); }, "self")};

// get_it2cf_piv
static auto const _c2py_fun_3935a1ff =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_it2cf_piv(); }, "self")};

// get_it2cf_zlu
static auto const _c2py_fun_bce7ad01 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_it2cf_zlu(); }, "self")};

// get_itnodes
static auto const _c2py_fun_aa929001 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_itnodes(); }, "self"),
                           c2py::cmethod([](_c2py_cls_13aa2484 const &self, int i) -> decltype(auto) { return self.get_itnodes(i); }, "self", "i")};

// get_rfnodes
static auto const _c2py_fun_b0e8eb0a =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.get_rfnodes(); }, "self"),
                           c2py::cmethod([](_c2py_cls_13aa2484 const &self, int i) -> decltype(auto) { return self.get_rfnodes(i); }, "self", "i")};

// innerprod_init
static auto const _c2py_fun_9be5b7dc =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.innerprod_init(); }, "self")};

// lambda
static auto const _c2py_fun_a4ce564b =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.lambda(); }, "self")};

// rank
static auto const _c2py_fun_6f84d67e =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.rank(); }, "self")};

// reflect
static auto const _c2py_fun_05e8b575 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_13aa2484 const &self,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &g)
      -> decltype(auto) {
     return self.template reflect<nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<>>>>(g);
   },
   "self", "g")};

// reflect_init
static auto const _c2py_fun_4dfe5204 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.reflect_init(); }, "self")};

// tconvolve_init
static auto const _c2py_fun_b1832453 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_13aa2484 const &self) -> decltype(auto) { return self.tconvolve_init(); }, "self")};

// vals2coefs
static auto const _c2py_fun_5ce3d7b4 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_13aa2484 const &self,
      const nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>> &g,
      bool transpose) -> decltype(auto) {
     return self.template vals2coefs<nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<>>>,
                                     std::complex<double>>(g, transpose);
   },
   "self", "g", "transpose"_a = false)};

static const auto _c2py_doc_e80ef343 = _c2py_fun_e80ef343.doc(R"DOC()DOC");
static const auto _c2py_doc_f1394f42 = _c2py_fun_f1394f42.doc(R"DOC()DOC");
static const auto _c2py_doc_15748ef8 = _c2py_fun_15748ef8.doc(R"DOC()DOC");
static const auto _c2py_doc_e22d0e54 = _c2py_fun_e22d0e54.doc(R"DOC()DOC");
static const auto _c2py_doc_8780216f = _c2py_fun_8780216f.doc(R"DOC()DOC");
static const auto _c2py_doc_0986d453 = _c2py_fun_0986d453.doc(R"DOC()DOC");
static const auto _c2py_doc_24b05ca2 = _c2py_fun_24b05ca2.doc(R"DOC()DOC");
static const auto _c2py_doc_80b3605b = _c2py_fun_80b3605b.doc(R"DOC()DOC");
static const auto _c2py_doc_3935a1ff = _c2py_fun_3935a1ff.doc(R"DOC()DOC");
static const auto _c2py_doc_bce7ad01 = _c2py_fun_bce7ad01.doc(R"DOC()DOC");
static const auto _c2py_doc_aa929001 = _c2py_fun_aa929001.doc(R"DOC()DOC");
static const auto _c2py_doc_b0e8eb0a = _c2py_fun_b0e8eb0a.doc(R"DOC()DOC");
static const auto _c2py_doc_9be5b7dc = _c2py_fun_9be5b7dc.doc(R"DOC()DOC");
static const auto _c2py_doc_a4ce564b = _c2py_fun_a4ce564b.doc(R"DOC()DOC");
static const auto _c2py_doc_6f84d67e = _c2py_fun_6f84d67e.doc(R"DOC()DOC");
static const auto _c2py_doc_05e8b575 = _c2py_fun_05e8b575.doc(R"DOC()DOC");
static const auto _c2py_doc_4dfe5204 = _c2py_fun_4dfe5204.doc(R"DOC()DOC");
static const auto _c2py_doc_b1832453 = _c2py_fun_b1832453.doc(R"DOC()DOC");
static const auto _c2py_doc_5ce3d7b4 = _c2py_fun_5ce3d7b4.doc(R"DOC()DOC");

// ----- Method table ----
// clang-format off
template <> PyMethodDef c2py::tp_methods<_c2py_cls_13aa2484>[] = {
   PMDF("build_evalvec", e80ef343),
   PMDF("coefs2eval", f1394f42),
   PMDF("coefs2vals", 15748ef8),
   PMDF("convolve", e22d0e54),
   PMDF("convolve_init", 8780216f),
   PMDF("get_cf2it", 0986d453),
   PMDF("get_ipmat", 24b05ca2),
   PMDF("get_it2cf_lu", 80b3605b),
   PMDF("get_it2cf_piv", 3935a1ff),
   PMDF("get_it2cf_zlu", bce7ad01),
   PMDF("get_itnodes", aa929001),
   PMDF("get_rfnodes", b0e8eb0a),
   PMDF("innerprod_init", 9be5b7dc),
   PMDF("lambda", a4ce564b),
   PMDF("rank", 6f84d67e),
   PMDF("reflect", 05e8b575),
   PMDF("reflect_init", 4dfe5204),
   PMDF("tconvolve_init", b1832453),
   PMDF("vals2coefs", 5ce3d7b4),
   {"__write_hdf5__", c2py::tpxx_write_h5<_c2py_cls_13aa2484>, METH_VARARGS, "  "},
   {"__getstate__", c2py::getstate_tuple<_c2py_cls_13aa2484>, METH_NOARGS, ""},
   {"__setstate__", c2py::setstate_tuple<_c2py_cls_13aa2484>, METH_O, ""},
   {nullptr, nullptr, 0, nullptr} // Sentinel
};
// clang-format on

template <> const std::string c2py::tp_doc<_c2py_cls_13aa2484> = R"DOC()DOC" + c2py::tp_ctor_doc<_c2py_cls_13aa2484>;

// ==================== module functions ====================

// build_dlr_rf
static auto const _c2py_fun_b8e4257b =
   c2py::dispatcher_f_kw_t{c2py::cfun([](double lambda, double eps, bool symmetrize) { return cppdlr::build_dlr_rf(lambda, eps, symmetrize); },
                                      "lambda", "eps", "symmetrize"),
                           c2py::cfun([](double lambda, double eps) { return cppdlr::build_dlr_rf(lambda, eps); }, "lambda", "eps")};

static const auto _c2py_doc_b8e4257b = _c2py_fun_b8e4257b.doc(R"DOC()DOC");
//--------------------- module function table  -----------------------------

// clang-format off
static PyMethodDef module_methods[] = {
   PMDF("build_dlr_rf", b8e4257b),
   {nullptr, nullptr, 0, nullptr}  // Sentinel
};
// clang-format on

//--------------------- module struct & init error definition ------------

//// module doc directly in the code or "" if not present...
/// Or mandatory ?
static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT,
                                        "pycppdlr",        /* name of module */
                                        R"RAWDOC()RAWDOC", /* module documentation, may be NULL */
                                        -1, /* size of per-interpreter state of the module, or -1 if the module keeps state in global variables. */
                                        module_methods,
                                        NULL,
                                        NULL,
                                        NULL,
                                        NULL};

//--------------------- module init function -----------------------------

extern "C" __attribute__((visibility("default"))) PyObject *PyInit_pycppdlr() {

  if (not c2py::check_python_version("pycppdlr")) return NULL;

  // import numpy iff 'numpy/arrayobject.h' included
#ifdef Py_ARRAYOBJECT_H
  import_array();
#endif

  PyObject *m;

  if (PyType_Ready(&c2py::wrap_pytype<_c2py_cls_13aa2484>) < 0) return NULL;

  m = PyModule_Create(&module_def);
  if (m == NULL) return NULL;

  if (not c2py::register_internal_types()) return NULL;
#define _add_type(T, N)                                                                                                                              \
  if (not c2py::add_type_object_to_main<T>(N, m)) return NULL
  _add_type(_c2py_cls_13aa2484, "ImTimeOps");
#undef _add_type

  c2py::pyref module = c2py::pyref::module("h5.formats");
  if (not module) return nullptr;
  c2py::pyref register_class = module.attr("register_class");

  register_h5_type<_c2py_cls_13aa2484>(register_class);

  return m;
}
#endif
// CLAIR_WRAP_GEN
