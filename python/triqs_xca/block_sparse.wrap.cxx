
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

// --------- class _c2py_cls_efedd95d -----------
using _c2py_cls_efedd95d                                            = triqs_xca::block_sparse::DiagramEvaluator;
template <> constexpr bool c2py::is_wrapped<_c2py_cls_efedd95d>     = true;
template <> inline constexpr auto c2py::tp_name<_c2py_cls_efedd95d> = "triqs_xca.block_sparse.DiagramEvaluator";
static const auto _c2py_init_823be880                               = c2py::dispatcher_c_kw_t{
   c2py::c_constructor<
      _c2py_cls_efedd95d,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<1> &>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad"),
   c2py::c_constructor<
      _c2py_cls_efedd95d,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<0> &>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad"),
   c2py::c_constructor<
      _c2py_cls_efedd95d,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<1> &, const std::vector<triqs::operators::many_body_operator_real> &,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad", "dynint_ops", "dynint_coeffs"),
   c2py::c_constructor<
      _c2py_cls_efedd95d,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<0> &, const std::vector<triqs::operators::many_body_operator_real> &,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad", "dynint_ops",
                                                                          "dynint_coeffs")};
template <> constexpr initproc c2py::tp_init<_c2py_cls_efedd95d> = c2py::pyfkw_constructor<_c2py_init_823be880>;
template <>
const std::string c2py::tp_ctor_doc<_c2py_cls_efedd95d> = _c2py_init_823be880.doc(
   R"DOC(
[1, 2] Constructor for DiagramEvaluator

------

[3, 4] Constructor for DiagramEvaluator with dynamical interactions

The interaction operators extend the flavour space as the orbital indices [n_hyb, n_hyb + n_int), grouped into their own
symmetry sets, and the coefficients are extended block-diagonally. hyb_coeffs must cover every fundamental operator of ad.

------

Parameters
----------
beta : {par_0}
   inverse temperature
Lambda : {par_1}
   DLR imaginary time cutoff
eps : {par_2}
   DLR imaginary time accuracy
hyb_poles : {par_3}
   hybridization poles
hyb_coeffs : {par_4}
   hybridization function coefficients at imaginary time nodes
G_ppsc : {par_5}
   pseudo-particle Green's function at imaginary time nodes
ad : {par_6}
   atom_diag object with Hamiltonian and field operators
tau_mesh : {par_7}
   TRIQS imaginary time DLR mesh
dynint_ops : {par_8}
   the n_int dynamical-interaction operators
dynint_coeffs : {par_9}
   dynamical-interaction coefficients, shape (p, n_int, n_int)
)DOC",
   {{},
    {},
    {},
    {c2py::python_typename<
       nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {},
    {c2py::python_typename<const triqs::atom_diag::atom_diag<1> &>(), c2py::python_typename<const triqs::atom_diag::atom_diag<0> &>()},
    {c2py::python_typename<triqs::mesh::dlr_imtime>()},
    {c2py::python_typename<const std::vector<triqs::operators::many_body_operator_real> &>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()}});
// compute_one_time_correlator
static auto const _c2py_fun_1cf6384f = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         const std::vector<triqs::operators::many_body_operator_real> &ops_tau, const std::vector<triqs::operators::many_body_operator_real> &ops_0,
         const triqs::atom_diag::atom_diag<1> &ad,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.template compute_one_time_correlator<true>(G_ppsc, ops_tau, ops_0, ad, topology, f_ix_vec); },
      "self", "G_ppsc", "ops_tau", "ops_0", "ad", "topology", "f_ix_vec"),
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         const std::vector<triqs::operators::many_body_operator_real> &ops_tau, const std::vector<triqs::operators::many_body_operator_real> &ops_0,
         const triqs::atom_diag::atom_diag<0> &ad,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.template compute_one_time_correlator<false>(G_ppsc, ops_tau, ops_0, ad, topology, f_ix_vec); },
      "self", "G_ppsc", "ops_tau", "ops_0", "ad", "topology", "f_ix_vec")};

// compute_self_energy
static auto const _c2py_fun_e5bb193a = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
         -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology); },
      "self", "G_ppsc", "topology"),
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         int f_ix) -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology, f_ix); },
      "self", "G_ppsc", "topology", "f_ix"),
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology, f_ix_vec); },
      "self", "G_ppsc", "topology", "f_ix_vec")};

// compute_single_ptcle_gf
static auto const _c2py_fun_d1c2d042 = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
         -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology); },
      "self", "G_ppsc", "topology"),
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         int f_ix) -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology, f_ix); },
      "self", "G_ppsc", "topology", "f_ix"),
   c2py::cmethod(
      [](_c2py_cls_efedd95d &self, triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology, f_ix_vec); },
      "self", "G_ppsc", "topology", "f_ix_vec")};

// get_num_self_energy_backbones
static auto const _c2py_fun_b413c901 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_efedd95d &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
      -> decltype(auto) { return self.get_num_self_energy_backbones(topology); },
   "self", "topology")};

// get_num_single_ptcle_gf_backbones
static auto const _c2py_fun_d08f0931 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_efedd95d &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
      -> decltype(auto) { return self.get_num_single_ptcle_gf_backbones(topology); },
   "self", "topology")};

// print_self_energy_backbone
static auto const _c2py_fun_c43b8258 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_efedd95d &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
      int f_ix) -> decltype(auto) { return self.print_self_energy_backbone(topology, f_ix); },
   "self", "topology", "f_ix")};

// print_single_ptcle_gf_backbone
static auto const _c2py_fun_879f2f68 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_efedd95d &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
      int f_ix) -> decltype(auto) { return self.print_single_ptcle_gf_backbone(topology, f_ix); },
   "self", "topology", "f_ix")};

// reset
static auto const _c2py_fun_b0d26158 =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_efedd95d &self) -> decltype(auto) { return self.reset(); }, "self")};

static const auto _c2py_doc_1cf6384f = _c2py_fun_1cf6384f.doc(R"DOC()DOC");
static const auto _c2py_doc_e5bb193a = _c2py_fun_e5bb193a.doc(R"DOC()DOC");
static const auto _c2py_doc_d1c2d042 = _c2py_fun_d1c2d042.doc(R"DOC()DOC");
static const auto _c2py_doc_b413c901 = _c2py_fun_b413c901.doc(R"DOC()DOC");
static const auto _c2py_doc_d08f0931 = _c2py_fun_d08f0931.doc(R"DOC()DOC");
static const auto _c2py_doc_c43b8258 = _c2py_fun_c43b8258.doc(R"DOC()DOC");
static const auto _c2py_doc_879f2f68 = _c2py_fun_879f2f68.doc(R"DOC()DOC");
static const auto _c2py_doc_b0d26158 = _c2py_fun_b0d26158.doc(R"DOC()DOC");

// ----- Method table ----
// clang-format off
template <> PyMethodDef c2py::tp_methods<_c2py_cls_efedd95d>[] = {
   PMDF("compute_one_time_correlator", 1cf6384f),
   PMDF("compute_self_energy", e5bb193a),
   PMDF("compute_single_ptcle_gf", d1c2d042),
   PMDF("get_num_self_energy_backbones", b413c901),
   PMDF("get_num_single_ptcle_gf_backbones", d08f0931),
   PMDF("print_self_energy_backbone", c43b8258),
   PMDF("print_single_ptcle_gf_backbone", 879f2f68),
   PMDF("reset", b0d26158),
   {nullptr, nullptr, 0, nullptr} // Sentinel
};
// clang-format on

constexpr auto _c2py_doc_member_690fb48f = R"DOC()DOC";
constexpr auto _c2py_doc_member_ec2cc1ad = R"DOC()DOC";
constexpr auto _c2py_doc_member_d02c9599 = R"DOC()DOC";
constexpr auto _c2py_doc_member_f64ab6b5 = R"DOC()DOC";
constexpr auto _c2py_doc_member_5c9f112b = R"DOC()DOC";
constexpr auto _c2py_doc_member_e92cbcf4 = R"DOC()DOC";
constexpr auto _c2py_doc_member_da3e2bcd = R"DOC()DOC";
constexpr auto _c2py_doc_member_c62c85db = R"DOC()DOC";
constexpr auto _c2py_doc_member_c52c8448 = R"DOC()DOC";
constexpr auto _c2py_doc_member_b4c75541 = R"DOC()DOC";
constexpr auto _c2py_doc_member_bdbe62ee = R"DOC()DOC";
constexpr auto _c2py_doc_member_04684bd5 = R"DOC()DOC";

// ----- Member and property table ----

template <>
constinit PyGetSetDef c2py::tp_getset<_c2py_cls_efedd95d>[] = {
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::beta, _c2py_cls_efedd95d>("beta", _c2py_doc_member_690fb48f),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::r, _c2py_cls_efedd95d>("r", _c2py_doc_member_ec2cc1ad),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::n, _c2py_cls_efedd95d>("n", _c2py_doc_member_d02c9599),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::n_hyb, _c2py_cls_efedd95d>("n_hyb", _c2py_doc_member_f64ab6b5),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::n_int, _c2py_cls_efedd95d>("n_int", _c2py_doc_member_5c9f112b),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::q, _c2py_cls_efedd95d>("q", _c2py_doc_member_e92cbcf4),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::Nmax, _c2py_cls_efedd95d>("Nmax", _c2py_doc_member_da3e2bcd),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::T, _c2py_cls_efedd95d>("T", _c2py_doc_member_c62c85db),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::U, _c2py_cls_efedd95d>("U", _c2py_doc_member_c52c8448),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::GKt, _c2py_cls_efedd95d>("GKt", _c2py_doc_member_b4c75541),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::Tkaps, _c2py_cls_efedd95d>("Tkaps", _c2py_doc_member_bdbe62ee),
   c2py::getsetdef_from_member<&_c2py_cls_efedd95d::Tmu, _c2py_cls_efedd95d>("Tmu", _c2py_doc_member_04684bd5),

   {nullptr, nullptr, nullptr, nullptr, nullptr}};

template <>
const std::string c2py::tp_doc<_c2py_cls_efedd95d> = R"DOC(Class for evaluating a diagram of a given order and topology in block-sparse storage
This class is used to evaluate all the backbone decompositions of a given order and topology. It reads the information from a Backbone object
and contains the Green's functions and creation/annihilation operators needed to actually compute the diagram. It also contains temporary 
data structures required for computation.)DOC"
   + std::string{"\n\n----------\n\n"} + c2py::tp_ctor_doc<_c2py_cls_efedd95d>;

// ==================== module functions ====================

// convolve_ppsc
static auto const _c2py_fun_83a9af88 = c2py::dispatcher_f_kw_t{
   c2py::cfun([](triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G1,
                 triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G2) { return triqs_xca::block_sparse::convolve_ppsc(G1, G2); },
              "G1", "G2")};

// expectation_value
static auto const _c2py_fun_14d9f3ef = c2py::dispatcher_f_kw_t{
   c2py::cfun(
      [](const triqs::operators::many_body_operator_real &op, const triqs::atom_diag::atom_diag<0> &ad,
         triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc) { return triqs_xca::block_sparse::expectation_value<false>(op, ad, G_ppsc); },
      "op", "ad", "G_ppsc"),
   c2py::cfun(
      [](const triqs::operators::many_body_operator_real &op, const triqs::atom_diag::atom_diag<1> &ad,
         triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G_ppsc) { return triqs_xca::block_sparse::expectation_value<true>(op, ad, G_ppsc); },
      "op", "ad", "G_ppsc")};

// trace
static auto const _c2py_fun_813d75ae =
   c2py::dispatcher_f_kw_t{c2py::cfun([](triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime> G) { return triqs_xca::block_sparse::trace(G); }, "G")};

static const auto _c2py_doc_83a9af88 = _c2py_fun_83a9af88.doc(R"DOC(
Compute the Volterra "convolution" of two pseudo-particle Green's functions

Parameters
----------
G1 : {par_0}
   Left Green's function
G2 : {par_1}
   Right Green's function

Returns
-------
{ret_0}
   Convolution (G1 * G2)()
)DOC",
                                                              {{c2py::python_typename<triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime>>()},
                                                               {c2py::python_typename<triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime>>()}},
                                                              {c2py::python_typename<triqs::gfs::block_gf<triqs::mesh::dlr_imtime>>()});
static const auto _c2py_doc_14d9f3ef = _c2py_fun_14d9f3ef.doc(
   R"DOC(
Compute the expectation value of the 2nd quantized operator op, <O> = -Tr[O G()]
using the AtomDiag instance ad to generate a block representation
and tracing with the many-body density matrix of the pseudo particle Green's function G_ppsc

Parameters
----------
op : {par_0}
   2nd quantization operator
ad : {par_1}
   AtomDiag object
G_ppsc : {par_2}
   Pseudo-particle Green's function

Returns
-------
{ret_0}
   Expectation value -Tr[G() O]
)DOC",
   {{c2py::python_typename<const triqs::operators::many_body_operator_real &>()},
    {c2py::python_typename<const triqs::atom_diag::atom_diag<0> &>(), c2py::python_typename<const triqs::atom_diag::atom_diag<1> &>()},
    {c2py::python_typename<triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime>>()}},
   {c2py::python_typename<nda::dcomplex>()});
static const auto _c2py_doc_813d75ae = _c2py_fun_813d75ae.doc(R"DOC(
Take the trace of a pseudo-particle Green's function

Parameters
----------
G : {par_0}
   Pseudo-particle Green's function
)DOC",
                                                              {{c2py::python_typename<triqs::gfs::block_gf_view<triqs::mesh::dlr_imtime>>()}});
//--------------------- module function table  -----------------------------

// clang-format off
static PyMethodDef module_methods[] = {
   PMDF("convolve_ppsc", 83a9af88),
   PMDF("expectation_value", 14d9f3ef),
   PMDF("trace", 813d75ae),
   {nullptr, nullptr, 0, nullptr}  // Sentinel
};
// clang-format on

//--------------------- module struct & init error definition ------------

//// module doc directly in the code or "" if not present...
/// Or mandatory ?
static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT,
                                        "block_sparse",    /* name of module */
                                        R"RAWDOC()RAWDOC", /* module documentation, may be NULL */
                                        -1, /* size of per-interpreter state of the module, or -1 if the module keeps state in global variables. */
                                        module_methods,
                                        NULL,
                                        NULL,
                                        NULL,
                                        NULL};

//--------------------- module init function -----------------------------

extern "C" __attribute__((visibility("default"))) PyObject *PyInit_block_sparse() {

  if (not c2py::check_python_version("block_sparse")) return NULL;

  // import numpy iff 'numpy/arrayobject.h' included
#ifdef Py_ARRAYOBJECT_H
  import_array();
#endif

  PyObject *m;

  if (PyType_Ready(&c2py::wrap_pytype<_c2py_cls_efedd95d>) < 0) return NULL;

  m = PyModule_Create(&module_def);
  if (m == NULL) return NULL;

  if (not c2py::register_internal_types()) return NULL;
#define _add_type(T, N)                                                                                                                              \
  if (not c2py::add_type_object_to_main<T>(N, m)) return NULL
  _add_type(_c2py_cls_efedd95d, "DiagramEvaluator");
#undef _add_type

  return m;
}
#endif
// CLAIR_WRAP_GEN
