/*
 * This file is part of TinyAD and released under the MIT license.
 *
 * Regression comparison for sculpting strokes that delete faces and insert
 * new faces with reused numeric IDs. The sequence below is fixed:
 *
 *   stage 0: four triangles on six vertices
 *   stroke 1: replace faces 0,1 by the opposite diagonal of the bottom quad
 *   stroke 2: replace faces 2,3 by the opposite diagonal of the top quad
 *   stroke 3: replace faces 0,2 with two unrelated connectivities
 *
 * For every stage the test compares:
 *   1. deterministic face/edge adjacency and versioned handle identities,
 *   2. TinyAD gradient and Hessian against an independent edge-assembly reference,
 *   3. the sparse vertex-edge pattern produced by the final sparse matrix,
 *   4. a stale optimizer that keeps the initial adjacency and its old function.
 */
#include <gtest/gtest.h>

#include <TinyAD/DynamicTopology.hh>

#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace
{

using Topology = TinyAD::dynamic_topology::VersionedTriangleTopology<int, int>;
using FaceHandle = Topology::FaceHandle;
using FaceRecord = Topology::FaceRecord;
using Stroke = Topology::Stroke;
using NewFace = TinyAD::dynamic_topology::NewTriangleFace<int, int>;

constexpr int kVertexCount = 6;
constexpr int kVariableDimension = 2;
constexpr double kEdgeCoefficient = 0.25;

NewFace replacement_face(const int id, const int a, const int b, const int c)
{
    return NewFace{ id, { a, b, c } };
}

std::vector<int> int_range(const int _count)
{
    std::vector<int> result(_count);
    std::iota(result.begin(), result.end(), 0);
    return result;
}

Stroke make_stroke(std::vector<int> removed, std::vector<NewFace> inserted)
{
    return Stroke{ std::move(removed), std::move(inserted) };
}

std::vector<FaceRecord> initial_faces()
{
    return {
        FaceRecord{ 0, 0, { 0, 1, 2 } },
        FaceRecord{ 1, 0, { 1, 3, 2 } },
        FaceRecord{ 2, 0, { 2, 3, 5 } },
        FaceRecord{ 3, 0, { 2, 5, 4 } },
    };
}

Eigen::MatrixXi initial_face_matrix()
{
    Eigen::MatrixXi F(4, 3);
    F << 0, 1, 2,
         1, 3, 2,
         2, 3, 5,
         2, 5, 4;
    return F;
}

std::vector<Stroke> fixed_strokes()
{
    return {
        // Flip the bottom quad diagonal shared by old faces 0 and 1.
        make_stroke(
            { 0, 1 },
            {
                replacement_face(0, 0, 2, 3),
                replacement_face(1, 0, 1, 3),
            }),

        // Flip the top quad diagonal shared by old faces 2 and 3.
        make_stroke(
            { 2, 3 },
            {
                replacement_face(2, 2, 3, 4),
                replacement_face(3, 3, 5, 4),
            }),

        // Reuse IDs 0 and 2 again with different connectivities.
        make_stroke(
            { 0, 2 },
            {
                replacement_face(0, 1, 2, 5),
                replacement_face(2, 0, 3, 4),
            }),
    };
}

Eigen::VectorXd fixed_positions()
{
    Eigen::VectorXd x(2 * kVertexCount);
    x << 0.00, 0.00,
         1.00, 0.15,
         0.12, 1.00,
         1.05, 1.08,
         0.00, 2.00,
         0.92, 1.85;
    return x;
}

struct ReferenceDerivatives
{
    double f = 0.0;
    Eigen::VectorXd g;
    Eigen::SparseMatrix<double> H;
};

// Independent assembly of the same per-face edge energy:
//   sum_f 0.25 * sum_edges ||p_u - p_v||^2
ReferenceDerivatives reference_edge_energy(
        const Topology& _topology,
        const Eigen::VectorXd& _x)
{
    const Eigen::Index n_vars = kVariableDimension * kVertexCount;
    ReferenceDerivatives result;
    result.g = Eigen::VectorXd::Zero(n_vars);

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(_topology.faces().size() * 3 * 4 * 4);

    auto add_edge = [&](const int u, const int v)
    {
        const Eigen::Vector2d du =
            _x.segment<2>(kVariableDimension * u) -
            _x.segment<2>(kVariableDimension * v);

        result.f += kEdgeCoefficient * du.squaredNorm();

        result.g.segment<2>(kVariableDimension * u) += 2.0 * kEdgeCoefficient * du;
        result.g.segment<2>(kVariableDimension * v) -= 2.0 * kEdgeCoefficient * du;

        for (int coord_u = 0; coord_u < kVariableDimension; ++coord_u)
        {
            for (int coord_v = 0; coord_v < kVariableDimension; ++coord_v)
            {
                const double diagonal = (coord_u == coord_v) ? 1.0 : 0.0;
                const double block = 2.0 * kEdgeCoefficient * diagonal;

                triplets.emplace_back(
                    kVariableDimension * u + coord_u,
                    kVariableDimension * u + coord_v,
                    block);
                triplets.emplace_back(
                    kVariableDimension * v + coord_u,
                    kVariableDimension * v + coord_v,
                    block);
                triplets.emplace_back(
                    kVariableDimension * u + coord_u,
                    kVariableDimension * v + coord_v,
                    -block);
                triplets.emplace_back(
                    kVariableDimension * v + coord_u,
                    kVariableDimension * u + coord_v,
                    -block);
            }
        }
    };

    for (const auto& [face_id, face] : _topology.faces())
    {
        for (int edge = 0; edge < 3; ++edge)
        {
            add_edge(face.vertices[edge], face.vertices[(edge + 1) % 3]);
        }
    }

    result.H.resize(n_vars, n_vars);
    result.H.setFromTriplets(triplets.begin(), triplets.end());
    result.H.makeCompressed();
    return result;
}

std::set<std::pair<int, int>> sparse_vertex_edges(
        const Eigen::SparseMatrix<double>& _H)
{
    std::set<std::pair<int, int>> edges;
    for (int outer = 0; outer < _H.outerSize(); ++outer)
    {
        for (Eigen::SparseMatrix<double>::InnerIterator it(_H, outer); it; ++it)
        {
            if (it.value() == 0.0)
                continue;

            const int vertex_row = static_cast<int>(it.row() / kVariableDimension);
            const int vertex_col = static_cast<int>(it.col() / kVariableDimension);
            if (vertex_row != vertex_col)
                edges.insert(std::minmax(vertex_row, vertex_col));
        }
    }
    return edges;
}

double sparse_dense_norm_difference(
        const Eigen::SparseMatrix<double>& _A,
        const Eigen::SparseMatrix<double>& _B)
{
    return (Eigen::MatrixXd(_A) - Eigen::MatrixXd(_B)).norm();
}

struct ExpectedStage
{
    std::vector<std::pair<int, int>> edges;
    std::map<int, std::array<int, 3>> vertices;
    std::map<int, std::uint64_t> generations;
    std::map<int, std::vector<int>> neighbors;
};

ExpectedStage expected_stage(const int _stage)
{
    ExpectedStage expected;

    auto add_face = [&](
            const int id,
            const std::uint64_t generation,
            const int a,
            const int b,
            const int c,
            std::vector<int> neighbors)
    {
        expected.vertices[id] = { a, b, c };
        expected.generations[id] = generation;
        expected.neighbors[id] = std::move(neighbors);
    };

    if (_stage == 0)
    {
        expected.edges = {
            { 0, 1 }, { 0, 2 }, { 1, 2 },
            { 1, 3 }, { 2, 3 }, { 2, 4 },
            { 2, 5 }, { 3, 5 }, { 4, 5 },
        };
        add_face(0, 1, 0, 1, 2, { 1 });
        add_face(1, 2, 1, 3, 2, { 0, 2 });
        add_face(2, 3, 2, 3, 5, { 1, 3 });
        add_face(3, 4, 2, 5, 4, { 2 });
    }
    else if (_stage == 1)
    {
        expected.edges = {
            { 0, 1 }, { 0, 2 }, { 0, 3 },
            { 1, 3 }, { 2, 3 }, { 2, 4 },
            { 2, 5 }, { 3, 5 }, { 4, 5 },
        };
        add_face(0, 5, 0, 2, 3, { 1, 2 });
        add_face(1, 6, 0, 1, 3, { 0 });
        add_face(2, 3, 2, 3, 5, { 0, 3 });
        add_face(3, 4, 2, 5, 4, { 2 });
    }
    else if (_stage == 2)
    {
        expected.edges = {
            { 0, 1 }, { 0, 2 }, { 0, 3 },
            { 1, 3 }, { 2, 3 }, { 2, 4 },
            { 3, 4 }, { 3, 5 }, { 4, 5 },
        };
        add_face(0, 5, 0, 2, 3, { 1, 2 });
        add_face(1, 6, 0, 1, 3, { 0 });
        add_face(2, 7, 2, 3, 4, { 0, 3 });
        add_face(3, 8, 3, 5, 4, { 2 });
    }
    else if (_stage == 3)
    {
        expected.edges = {
            { 0, 1 }, { 0, 3 }, { 0, 4 },
            { 1, 2 }, { 1, 3 }, { 1, 5 },
            { 2, 5 }, { 3, 4 }, { 3, 5 }, { 4, 5 },
        };
        add_face(0, 9, 1, 2, 5, {});
        add_face(1, 6, 0, 1, 3, { 2 });
        add_face(2, 10, 0, 3, 4, { 1, 3 });
        add_face(3, 8, 3, 5, 4, { 2 });
    }
    else
    {
        ADD_FAILURE() << "Unknown fixed comparison stage: " << _stage;
    }

    return expected;
}

void verify_adjacency(const Topology& _topology, const ExpectedStage& _expected)
{
    EXPECT_EQ(_topology.current_edges(), _expected.edges);

    const std::map<FaceHandle, std::vector<FaceHandle>> adjacency =
        _topology.face_adjacency();
    const std::vector<FaceHandle> handles = _topology.handles();
    std::map<int, FaceHandle> handle_by_id;
    for (const FaceHandle& handle : handles)
        handle_by_id[handle.id] = handle;

    ASSERT_EQ(adjacency.size(), _expected.neighbors.size());
    ASSERT_EQ(handles.size(), _expected.vertices.size());

    for (const auto& [face_id, expected_neighbors] : _expected.neighbors)
    {
        const FaceHandle handle = handle_by_id.at(face_id);
        const FaceRecord& record = _topology.face(handle);

        EXPECT_EQ(record.vertices, _expected.vertices.at(face_id));
        EXPECT_EQ(handle.generation, _expected.generations.at(face_id));

        std::vector<int> actual_neighbor_ids;
        const auto adjacency_it = adjacency.find(handle);
        ASSERT_NE(adjacency_it, adjacency.end());
        for (const FaceHandle& neighbor : adjacency_it->second)
            actual_neighbor_ids.push_back(neighbor.id);

        EXPECT_EQ(actual_neighbor_ids, expected_neighbors);
    }
}

} // namespace

TEST(DynamicTopologyTest, VersionedReusedFaceIdIsNewIdentity)
{
    Topology topology(initial_faces());
    const FaceHandle old_handle = topology.handles().front();

    Stroke stroke;
    stroke.removed_face_ids = { 0 };
    stroke.inserted_faces.push_back(replacement_face(0, 0, 1, 2)); // Same vertices, new incarnation.
    topology.apply_stroke(stroke);

    const FaceHandle new_handle = topology.handles().front();
    EXPECT_EQ(old_handle.id, new_handle.id);
    EXPECT_NE(old_handle.generation, new_handle.generation);
    EXPECT_FALSE(topology.contains(old_handle));
    EXPECT_THROW(topology.face(old_handle), std::out_of_range);
    EXPECT_NO_THROW(topology.face(new_handle));
    const std::array<int, 3> expected_vertices{ 0, 1, 2 };
    EXPECT_EQ(topology.face(new_handle).vertices, expected_vertices);
}

TEST(DynamicTopologyTest, FixedSequenceComparesAdjacencyGradientAndSparseMatrix)
{
    Topology topology(initial_faces());
    const std::vector<Stroke> strokes = fixed_strokes();
    const Eigen::VectorXd x = fixed_positions();

    // The old optimizer is constructed once with the initial integer face
    // matrix. It deliberately never sees the fixed delete/insert sequence.
    auto stale_function = TinyAD::scalar_function<2>(int_range(kVertexCount));
    const Eigen::MatrixXi stale_F = initial_face_matrix();
    stale_function.add_elements<3>(
            TinyAD::range(4),
            [&](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const int face_id = static_cast<int>(element.handle);
        Eigen::Vector<T, 2> a = element.variables(stale_F(face_id, 0));
        Eigen::Vector<T, 2> b = element.variables(stale_F(face_id, 1));
        Eigen::Vector<T, 2> c = element.variables(stale_F(face_id, 2));
        return kEdgeCoefficient *
               ((a - b).squaredNorm() + (b - c).squaredNorm() + (c - a).squaredNorm());
    });

    auto [stale_f0, stale_g0, stale_H0] = stale_function.eval_with_derivatives(x);
    const ReferenceDerivatives initial_reference = reference_edge_energy(topology, x);
    EXPECT_NEAR(stale_f0, initial_reference.f, 1e-12);
    EXPECT_LT((stale_g0 - initial_reference.g).norm(), 1e-12);
    EXPECT_LT(sparse_dense_norm_difference(stale_H0, initial_reference.H), 1e-12);

    using Problem = TinyAD::dynamic_topology::DynamicScalarProblem<2, double, int, FaceHandle>;
    Problem problem(
            int_range(kVertexCount),
            topology.handles(),
            [&](TinyAD::ScalarFunction<2, double, int>& function,
                const std::vector<FaceHandle>& handles)
    {
        function.add_elements<3>(
                handles,
                [&](auto& element) -> TINYAD_SCALAR_TYPE(element)
        {
            const FaceRecord& face = topology.face(element.handle);
            using T = TINYAD_SCALAR_TYPE(element);
            Eigen::Vector<T, 2> a = element.variables(face.vertices[0]);
            Eigen::Vector<T, 2> b = element.variables(face.vertices[1]);
            Eigen::Vector<T, 2> c = element.variables(face.vertices[2]);
            return kEdgeCoefficient *
                   ((a - b).squaredNorm() + (b - c).squaredNorm() + (c - a).squaredNorm());
        });
    });

    auto [correct_f0, correct_g0, correct_H0] = problem.eval_with_derivatives(x);
    EXPECT_NEAR(correct_f0, initial_reference.f, 1e-12);
    EXPECT_LT((correct_g0 - initial_reference.g).norm(), 1e-12);
    EXPECT_LT(sparse_dense_norm_difference(correct_H0, initial_reference.H), 1e-12);
    verify_adjacency(topology, expected_stage(0));

    std::cout << "\nDynamic topology fixed sequence comparison\n";
    std::cout << "stage | current edges | corrected ||g-g_ref|| | stale ||g-g0|| | "
                 "corrected ||H-H_ref|| | stale ||H-H0|| | nonzero sparse entries\n";
    std::cout << "0     | " << topology.current_edges().size()
              << "             | " << (correct_g0 - initial_reference.g).norm()
              << " | 0 | "
              << sparse_dense_norm_difference(correct_H0, initial_reference.H)
              << " | 0 | "
              << correct_H0.nonZeros() << '\n';

    for (int stage = 1; stage <= static_cast<int>(strokes.size()); ++stage)
    {
        topology.apply_stroke(strokes[stage - 1]);
        problem.set_element_handles(topology.handles());

        verify_adjacency(topology, expected_stage(stage));

        auto [stale_f, stale_g, stale_H] = stale_function.eval_with_derivatives(x);
        auto [correct_f, correct_g, correct_H] = problem.eval_with_derivatives(x);
        const ReferenceDerivatives reference = reference_edge_energy(topology, x);

        EXPECT_NEAR(correct_f, reference.f, 1e-10);
        EXPECT_LT((correct_g - reference.g).norm(), 1e-10);
        EXPECT_LT(sparse_dense_norm_difference(correct_H, reference.H), 1e-10);

        // The frozen optimizer continues to assemble the initial adjacency.
        EXPECT_LT((stale_g - stale_g0).norm(), 1e-14);
        EXPECT_LT(sparse_dense_norm_difference(stale_H, stale_H0), 1e-14);

        // The rebuilt problem must follow the new topology at every stroke.
        EXPECT_GT((correct_g - stale_g).norm(), 1e-4);
        EXPECT_GT(sparse_dense_norm_difference(correct_H, stale_H), 1e-4);

        const std::vector<std::pair<int, int>> expected_edges = topology.current_edges();
        const std::set<std::pair<int, int>> expected_vertex_edges(
                expected_edges.begin(), expected_edges.end());
        EXPECT_EQ(sparse_vertex_edges(correct_H), expected_vertex_edges);

        // The stale matrix keeps the initial edge pattern and must differ in
        // its sparse vertex-edge support after the first replacement.
        EXPECT_NE(sparse_vertex_edges(stale_H), expected_vertex_edges);

        std::cout << stage << "     | " << topology.current_edges().size()
                  << "             | " << (correct_g - reference.g).norm()
                  << " | " << (stale_g - stale_g0).norm()
                  << " | " << sparse_dense_norm_difference(correct_H, reference.H)
                  << " | " << sparse_dense_norm_difference(stale_H, stale_H0)
                  << " | " << correct_H.nonZeros() << '\n';
    }
}

TEST(DynamicTopologyTest, StaticIntegerHandleInterfaceRemainsUsable)
{
    Eigen::MatrixXi F(1, 3);
    F << 0, 1, 2;

    auto function = TinyAD::scalar_function<2>(int_range(3));
    function.add_elements<3>(
            TinyAD::range(1),
            [&](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const int face_id = static_cast<int>(element.handle);
        Eigen::Vector<T, 2> a = element.variables(F(face_id, 0));
        Eigen::Vector<T, 2> b = element.variables(F(face_id, 1));
        Eigen::Vector<T, 2> c = element.variables(F(face_id, 2));
        return (a - b).squaredNorm() + (b - c).squaredNorm() + (c - a).squaredNorm();
    });

    Eigen::VectorXd x(6);
    x << 0.0, 0.0,
         1.0, 0.0,
         0.0, 1.0;

    auto [f, g, H] = function.eval_with_derivatives(x);
    EXPECT_DOUBLE_EQ(f, 4.0);

    Eigen::VectorXd expected_g(6);
    expected_g << -2.0, -2.0,
                   4.0, -2.0,
                  -2.0,  4.0;
    EXPECT_TRUE(g.isApprox(expected_g, 1e-12));
    EXPECT_EQ(H.rows(), 6);
    EXPECT_EQ(H.cols(), 6);
}

TEST(DynamicTopologyTest, VariableHandlesAndSparseDimensionsMigrateWithUpdate)
{
    using Problem = TinyAD::dynamic_topology::DynamicScalarProblem<1, double, int, int>;

    Eigen::MatrixXi F(1, 3);
    F << 0, 1, 2;

    Problem problem(
            { 0, 1, 2 },
            { 0 },
            [&](Problem::Function& function, const std::vector<int>& handles)
    {
        function.add_elements<3>(
                handles,
                [&](auto& element) -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int face_id = static_cast<int>(element.handle);
            T a = element.variable(F(face_id, 0));
            T b = element.variable(F(face_id, 1));
            T c = element.variable(F(face_id, 2));
            return (a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a);
        });
    });

    Eigen::VectorXd old_x(3);
    old_x << 1.0, 2.0, 3.0;
    auto [old_f, old_g, old_H] = problem.eval_with_derivatives(old_x);
    EXPECT_EQ(old_H.rows(), 3);
    EXPECT_DOUBLE_EQ(old_f, 1.0 + 1.0 + 4.0);

    Eigen::VectorXd new_x = Problem::remap_x(old_x, { 0, 1, 2 }, { 0, 1, 2, 3 }, 5.0);
    EXPECT_EQ(new_x.size(), 4);
    EXPECT_TRUE(new_x.head(3).isApprox(old_x));
    EXPECT_DOUBLE_EQ(new_x[3], 5.0);

    problem.set_variable_handles({ 0, 1, 2, 3 });
    F << 0, 1, 3; // Reused face ID now connects the new variable handle.
    problem.rebuild();

    auto [new_f, new_g, new_H] = problem.eval_with_derivatives(new_x);
    EXPECT_EQ(new_H.rows(), 4);
    EXPECT_EQ(new_H.cols(), 4);
    EXPECT_NEAR(new_f, 1.0 + 9.0 + 16.0, 1e-12);
    EXPECT_LT(std::abs(new_g[2]), 1e-14); // Vertex 2 is no longer incident.
    EXPECT_DOUBLE_EQ(new_H.coeff(2, 2), 0.0);
    EXPECT_NE(new_H.coeff(0, 3), 0.0);
    EXPECT_NE(new_H.coeff(1, 3), 0.0);
    EXPECT_EQ(new_H.coeff(0, 2), 0.0);
    EXPECT_EQ(new_H.coeff(1, 2), 0.0);
}
