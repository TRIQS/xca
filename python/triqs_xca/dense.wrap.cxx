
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

// --------- class _c2py_cls_ee07e981 -----------
using _c2py_cls_ee07e981                                            = triqs_xca::dense::DenseDiagramEvaluator;
template <> constexpr bool c2py::is_wrapped<_c2py_cls_ee07e981>     = true;
template <> inline constexpr auto c2py::tp_name<_c2py_cls_ee07e981> = "triqs_xca.dense.DenseDiagramEvaluator";
static const auto _c2py_init_3a3f7f0a                               = c2py::dispatcher_c_kw_t{
   c2py::c_constructor<
      _c2py_cls_ee07e981,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<1> &>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad"),
   c2py::c_constructor<
      _c2py_cls_ee07e981,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<0> &>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad"),
   c2py::c_constructor<
      _c2py_cls_ee07e981,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<1> &, const std::vector<triqs::operators::many_body_operator_real> &,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad", "dynint_ops", "dynint_coeffs"),
   c2py::c_constructor<
      _c2py_cls_ee07e981,
      nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>,
      triqs::mesh::dlr_imtime, const triqs::atom_diag::atom_diag<0> &, const std::vector<triqs::operators::many_body_operator_real> &,
      nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                            nda::borrowed<nda::mem::AddressSpace::Host>>>("hyb_poles", "hyb_coeffs", "tau_mesh", "ad", "dynint_ops",
                                                                          "dynint_coeffs")};
template <> constexpr initproc c2py::tp_init<_c2py_cls_ee07e981> = c2py::pyfkw_constructor<_c2py_init_3a3f7f0a>;
template <>
const std::string c2py::tp_ctor_doc<_c2py_cls_ee07e981> = _c2py_init_3a3f7f0a.doc(
   R"DOC(
Constructor for DiagramEvaluator

Parameters
----------
hyb_poles : {par_0}
   hybridization poles
hyb_coeffs : {par_1}
   hybridization function coefficients (at poles)
tau_mesh : {par_2}
   TRIQS imagnary time DLR mesh
ad : {par_3}
   TRIQS atom_diag object with Hamiltonian and field operators
dynint_ops : {par_4}
   vector of many_body_operator_real objects representing the dynamic interactions
dynint_coeffs : {par_5}
   array of coefficients for the dynamic interactions (also using hyb_poles)
)DOC",
   {{c2py::python_typename<
       nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<triqs::mesh::dlr_imtime>()},
    {c2py::python_typename<const triqs::atom_diag::atom_diag<1> &>(), c2py::python_typename<const triqs::atom_diag::atom_diag<0> &>()},
    {c2py::python_typename<const std::vector<triqs::operators::many_body_operator_real> &>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()}});
// compute_one_time_correlator
static auto const _c2py_fun_6b2aa5f3 = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         const std::vector<triqs::operators::many_body_operator_real> &ops_tau, const std::vector<triqs::operators::many_body_operator_real> &ops_0,
         const triqs::atom_diag::atom_diag<1> &ad,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.template compute_one_time_correlator<true>(G_ppsc, ops_tau, ops_0, ad, topology, f_ix_vec); },
      "self", "G_ppsc", "ops_tau", "ops_0", "ad", "topology", "f_ix_vec"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         const std::vector<triqs::operators::many_body_operator_real> &ops_tau, const std::vector<triqs::operators::many_body_operator_real> &ops_0,
         const triqs::atom_diag::atom_diag<0> &ad,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.template compute_one_time_correlator<false>(G_ppsc, ops_tau, ops_0, ad, topology, f_ix_vec); },
      "self", "G_ppsc", "ops_tau", "ops_0", "ad", "topology", "f_ix_vec")};

// compute_self_energy
static auto const _c2py_fun_197263b6 = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
         -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology); },
      "self", "G_ppsc", "topology"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         int f_ix) -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology, f_ix); },
      "self", "G_ppsc", "topology", "f_ix"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.compute_self_energy(G_ppsc, topology, f_ix_vec); },
      "self", "G_ppsc", "topology", "f_ix_vec")};

// compute_self_energy_by_pairs
static auto const _c2py_fun_b07a9798 = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
         -> decltype(auto) { return self.compute_self_energy_by_pairs(G_ppsc, topology); },
      "self", "G_ppsc", "topology"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         int f_ix) -> decltype(auto) { return self.compute_self_energy_by_pairs(G_ppsc, topology, f_ix); },
      "self", "G_ppsc", "topology", "f_ix"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.compute_self_energy_by_pairs(G_ppsc, topology, f_ix_vec); },
      "self", "G_ppsc", "topology", "f_ix_vec")};

// compute_single_ptcle_gf
static auto const _c2py_fun_d39600f6 = c2py::dispatcher_f_kw_t{
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
         -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology); },
      "self", "G_ppsc", "topology"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         int f_ix) -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology, f_ix); },
      "self", "G_ppsc", "topology", "f_ix"),
   c2py::cmethod(
      [](_c2py_cls_ee07e981 &self, triqs_xca::dense::DenseDiagramEvaluator::gf_vt G_ppsc,
         nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology,
         nda::basic_array_view<const int, 1, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> f_ix_vec)
         -> decltype(auto) { return self.compute_single_ptcle_gf(G_ppsc, topology, f_ix_vec); },
      "self", "G_ppsc", "topology", "f_ix_vec")};

// get_num_self_energy_backbones
static auto const _c2py_fun_d75e203d = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_ee07e981 &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
      -> decltype(auto) { return self.get_num_self_energy_backbones(topology); },
   "self", "topology")};

// get_num_single_ptcle_gf_backbones
static auto const _c2py_fun_af5a6ef5 = c2py::dispatcher_f_kw_t{c2py::cmethod(
   [](_c2py_cls_ee07e981 &self,
      nda::basic_array_view<const int, 2, nda::C_stride_layout, 'A', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>> topology)
      -> decltype(auto) { return self.get_num_single_ptcle_gf_backbones(topology); },
   "self", "topology")};

// reset
static auto const _c2py_fun_19d5a02c =
   c2py::dispatcher_f_kw_t{c2py::cmethod([](_c2py_cls_ee07e981 &self) -> decltype(auto) { return self.reset(); }, "self")};

static const auto _c2py_doc_6b2aa5f3 = _c2py_fun_6b2aa5f3.doc(R"DOC()DOC");
static const auto _c2py_doc_197263b6 = _c2py_fun_197263b6.doc(R"DOC()DOC");
static const auto _c2py_doc_b07a9798 = _c2py_fun_b07a9798.doc(R"DOC()DOC");
static const auto _c2py_doc_d39600f6 = _c2py_fun_d39600f6.doc(R"DOC()DOC");
static const auto _c2py_doc_d75e203d = _c2py_fun_d75e203d.doc(R"DOC()DOC");
static const auto _c2py_doc_af5a6ef5 = _c2py_fun_af5a6ef5.doc(R"DOC()DOC");
static const auto _c2py_doc_19d5a02c = _c2py_fun_19d5a02c.doc(R"DOC()DOC");

// ----- Method table ----
// clang-format off
template <> PyMethodDef c2py::tp_methods<_c2py_cls_ee07e981>[] = {
   PMDF("compute_one_time_correlator", 6b2aa5f3),
   PMDF("compute_self_energy", 197263b6),
   PMDF("compute_self_energy_by_pairs", b07a9798),
   PMDF("compute_single_ptcle_gf", d39600f6),
   PMDF("get_num_self_energy_backbones", d75e203d),
   PMDF("get_num_single_ptcle_gf_backbones", af5a6ef5),
   PMDF("reset", 19d5a02c),
   {nullptr, nullptr, 0, nullptr} // Sentinel
};
// clang-format on

constexpr auto _c2py_doc_member_3a332eff = R"DOC()DOC";
constexpr auto _c2py_doc_member_c6869373 = R"DOC()DOC";
constexpr auto _c2py_doc_member_bc27f380 = R"DOC()DOC";
constexpr auto _c2py_doc_member_c89ee867 = R"DOC()DOC";
constexpr auto _c2py_doc_member_9ab24649 = R"DOC()DOC";
constexpr auto _c2py_doc_member_96b23ffd = R"DOC()DOC";
constexpr auto _c2py_doc_member_3575be91 = R"DOC()DOC";
constexpr auto _c2py_doc_member_b42d7867 = R"DOC()DOC";
constexpr auto _c2py_doc_member_76b20d9d = R"DOC()DOC";
constexpr auto _c2py_doc_member_963d4418 = R"DOC()DOC";
constexpr auto _c2py_doc_member_7cb2170f = R"DOC()DOC";
constexpr auto _c2py_doc_member_7bb2157c = R"DOC()DOC";
constexpr auto _c2py_doc_member_5a14f7dd = R"DOC()DOC";
constexpr auto _c2py_doc_member_d913c4c2 = R"DOC()DOC";
constexpr auto _c2py_doc_member_abf42d49 = R"DOC()DOC";

// ----- Member and property table ----

template <>
constinit PyGetSetDef c2py::tp_getset<_c2py_cls_ee07e981>[] = {
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::tau_mesh, _c2py_cls_ee07e981>("tau_mesh", _c2py_doc_member_3a332eff),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::beta, _c2py_cls_ee07e981>("beta", _c2py_doc_member_c6869373),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::itops, _c2py_cls_ee07e981>("itops", _c2py_doc_member_bc27f380),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::dlr_it, _c2py_cls_ee07e981>("dlr_it", _c2py_doc_member_c89ee867),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::r, _c2py_cls_ee07e981>("r", _c2py_doc_member_9ab24649),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::n, _c2py_cls_ee07e981>("n", _c2py_doc_member_96b23ffd),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::n_hyb, _c2py_cls_ee07e981>("n_hyb", _c2py_doc_member_3575be91),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::n_int, _c2py_cls_ee07e981>("n_int", _c2py_doc_member_b42d7867),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::N, _c2py_cls_ee07e981>("N", _c2py_doc_member_76b20d9d),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::Sigma, _c2py_cls_ee07e981>("Sigma", _c2py_doc_member_963d4418),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::T, _c2py_cls_ee07e981>("T", _c2py_doc_member_7cb2170f),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::U, _c2py_cls_ee07e981>("U", _c2py_doc_member_7bb2157c),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::GKt, _c2py_cls_ee07e981>("GKt", _c2py_doc_member_5a14f7dd),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::Tkaps, _c2py_cls_ee07e981>("Tkaps", _c2py_doc_member_d913c4c2),
   c2py::getsetdef_from_member<&_c2py_cls_ee07e981::Tmu, _c2py_cls_ee07e981>("Tmu", _c2py_doc_member_abf42d49),

   {nullptr, nullptr, nullptr, nullptr, nullptr}};

template <>
const std::string c2py::tp_doc<_c2py_cls_ee07e981> = R"DOC(Class for evaluating a diagram of a given order and topology
This class is used to evaluate all the backbone decompositions of a given
order and topology. It reads the information from a Backbone object and
contains the Green's functions and creation/annihilation operators needed to
actually compute the diagram. It also contains temporary arrays required for
computation.)DOC"
   + std::string{"\n\n----------\n\n"} + c2py::tp_ctor_doc<_c2py_cls_ee07e981>;

// ==================== module functions ====================

// NCA_dense
static auto const _c2py_fun_b437352d =
   c2py::dispatcher_f_kw_t{c2py::cfun([](nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                               nda::borrowed<nda::mem::AddressSpace::Host>>
                                            hyb,
                                         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                               nda::borrowed<nda::mem::AddressSpace::Host>>
                                            hyb_refl,
                                         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                               nda::borrowed<nda::mem::AddressSpace::Host>>
                                            Gt,
                                         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                               nda::borrowed<nda::mem::AddressSpace::Host>>
                                            Fs,
                                         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                               nda::borrowed<nda::mem::AddressSpace::Host>>
                                            F_dags) { return triqs_xca::block_sparse::NCA_dense(hyb, hyb_refl, Gt, Fs, F_dags); },
                                      "hyb", "hyb_refl", "Gt", "Fs", "F_dags")};

// OCA_dense
static auto const _c2py_fun_790be4f6 = c2py::dispatcher_f_kw_t{
   c2py::cfun([](nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                       nda::borrowed<nda::mem::AddressSpace::Host>>
                    hyb,
                 cppdlr::imtime_ops itops, double beta,
                 nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                       nda::borrowed<nda::mem::AddressSpace::Host>>
                    Gt,
                 nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                       nda::borrowed<nda::mem::AddressSpace::Host>>
                    Fs,
                 nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                       nda::borrowed<nda::mem::AddressSpace::Host>>
                    F_dags) { return triqs_xca::block_sparse::OCA_dense(hyb, itops, beta, Gt, Fs, F_dags); },
              "hyb", "itops", "beta", "Gt", "Fs", "F_dags"),
   c2py::cfun(
      [](nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            hyb,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            hyb_coeffs,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            hyb_refl,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            hyb_refl_coeffs,
         nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>
            hyb_poles,
         cppdlr::imtime_ops &itops, double beta,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            Gt,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            Fs,
         nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                               nda::borrowed<nda::mem::AddressSpace::Host>>
            F_dags) {
        return triqs_xca::block_sparse::OCA_dense(hyb, hyb_coeffs, hyb_refl, hyb_refl_coeffs, hyb_poles, itops, beta, Gt, Fs, F_dags);
      },
      "hyb", "hyb_coeffs", "hyb_refl", "hyb_refl_coeffs", "hyb_poles", "itops", "beta", "Gt", "Fs", "F_dags")};

static const auto _c2py_doc_b437352d =
   _c2py_fun_b437352d.doc(R"DOC(
Evaluate NCA self-energy term using dense storage

Parameters
----------
hyb : {par_0}
   hybridization function
hyb_refl : {par_1}
   hyb evaluated at (beta - tau)
Gt : {par_2}
   Greens function
Fs : {par_3}
   vector of annihilation operators
F_dags : {par_4}
   vector of creation operators
)DOC",
                          {{c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A',
                                                                        nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
                           {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A',
                                                                        nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
                           {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A',
                                                                        nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
                           {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A',
                                                                        nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()},
                           {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A',
                                                                        nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()}});
static const auto _c2py_doc_790be4f6 = _c2py_fun_790be4f6.doc(
   R"DOC(
[1] Evaluate OCA using dense storage

------

[2] Evaluate OCA using dense storage and allow user to provide hybridization poles and coefficients

------

Parameters
----------
hyb : {par_0}
   hybridization function at imaginary time nodes
itops : {par_1}
   cppdlr imaginary time object
beta : {par_2}
   inverse temperature
Gt : {par_3}
   Greens function
Fs : {par_4}
   F operator
hyb_coeffs : {par_5}
   hybridization coefficients
hyb_refl : {par_6}
   hybridization function eval'd at negative imag. times
hyb_refl_coeffs : {par_7}
   hybridization coefficients at negative imag. times
hyb_poles : {par_8}
   hybridization poles

Returns
-------
{ret_0}
   OCA term of self-energy
)DOC",
   {{c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<cppdlr::imtime_ops>(), c2py::python_typename<cppdlr::imtime_ops &>()},
    {c2py::python_typename<double>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<nda::basic_array_view<const std::complex<double>, 3, nda::C_stride_layout, 'A', nda::default_accessor,
                                                 nda::borrowed<nda::mem::AddressSpace::Host>>>()},
    {c2py::python_typename<
       nda::basic_array_view<const double, 1, nda::C_stride_layout, 'V', nda::default_accessor, nda::borrowed<nda::mem::AddressSpace::Host>>>()}},
   {c2py::python_typename<
      nda::basic_array<std::complex<double>, 3, nda::C_layout, 'A', nda::heap_basic<nda::mem::mallocator<nda::mem::AddressSpace::Host>>>>()});
//--------------------- module function table  -----------------------------

// clang-format off
static PyMethodDef module_methods[] = {
   PMDF("NCA_dense", b437352d),
   PMDF("OCA_dense", 790be4f6),
   {nullptr, nullptr, 0, nullptr}  // Sentinel
};
// clang-format on

//--------------------- module struct & init error definition ------------

//// module doc directly in the code or "" if not present...
/// Or mandatory ?
static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT,
                                        "dense",           /* name of module */
                                        R"RAWDOC()RAWDOC", /* module documentation, may be NULL */
                                        -1, /* size of per-interpreter state of the module, or -1 if the module keeps state in global variables. */
                                        module_methods,
                                        NULL,
                                        NULL,
                                        NULL,
                                        NULL};

//--------------------- module init function -----------------------------

extern "C" __attribute__((visibility("default"))) PyObject *PyInit_dense() {

  if (not c2py::check_python_version("dense")) return NULL;

  // import numpy iff 'numpy/arrayobject.h' included
#ifdef Py_ARRAYOBJECT_H
  import_array();
#endif

  PyObject *m;

  if (PyType_Ready(&c2py::wrap_pytype<_c2py_cls_ee07e981>) < 0) return NULL;

  m = PyModule_Create(&module_def);
  if (m == NULL) return NULL;

  if (not c2py::register_internal_types()) return NULL;
#define _add_type(T, N)                                                                                                                              \
  if (not c2py::add_type_object_to_main<T>(N, m)) return NULL
  _add_type(_c2py_cls_ee07e981, "DenseDiagramEvaluator");
#undef _add_type

  return m;
}
#endif
// CLAIR_WRAP_GEN
