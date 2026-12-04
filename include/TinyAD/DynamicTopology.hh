/*
 * This file is part of TinyAD and released under the MIT license.
 * Author: Patrick Schmidt
 */
#pragma once

#include <TinyAD/ScalarFunction.hh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace TinyAD
{

namespace dynamic_topology
{

/**
 * Handle for an element whose numeric ID can be reused after a topology edit.
 *
 * The `id` is the mesh-library face/index (e.g. face 7). The `generation`
 * identifies the particular incarnation of that ID. A face deleted and later
 * re-inserted with the same numeric ID receives a new generation, so stale
 * handles from the previous stroke cannot resolve to the new face.
 */
template <typename IdT = int, typename GenerationT = std::uint64_t>
struct VersionedHandle
{
    IdT id = IdT{};
    GenerationT generation = GenerationT{};

    constexpr bool operator==(const VersionedHandle& _other) const
    {
        return id == _other.id && generation == _other.generation;
    }

    constexpr bool operator!=(const VersionedHandle& _other) const
    {
        return !(*this == _other);
    }

    constexpr bool operator<(const VersionedHandle& _other) const
    {
        if (id != _other.id)
            return id < _other.id;
        return generation < _other.generation;
    }
};

/**
 * A newly inserted triangle. The topology assigns the generation.
 */
template <typename FaceIdT, typename VertexIdT>
struct NewTriangleFace
{
    FaceIdT id{};
    std::array<VertexIdT, 3> vertices{};
};

/**
 * One deterministic sculpting stroke.
 *
 * `removed_face_ids` are deleted first. `inserted_faces` may reuse those
 * numeric IDs; the topology gives every inserted record a fresh generation.
 */
template <typename FaceIdT, typename VertexIdT>
struct SculptStroke
{
    std::vector<FaceIdT> removed_face_ids;
    std::vector<NewTriangleFace<FaceIdT, VertexIdT>> inserted_faces;
};

/**
 * Current incarnation of a triangle face.
 */
template <typename FaceIdT, typename VertexIdT>
struct TriangleFaceRecord
{
    FaceIdT id{};
    std::uint64_t generation = 0;
    std::array<VertexIdT, 3> vertices{};
};

/**
 * Mutable triangle topology with versioned face identity and deterministic
 * adjacency queries.
 *
 * This class stores only topology. Geometry and active variables remain in
 * the caller's Eigen vector / mesh data. Use `handles()` as the element range
 * for a freshly rebuilt TinyAD function after every stroke.
 */
template <typename FaceIdT = int, typename VertexIdT = int>
class VersionedTriangleTopology
{
public:
    using FaceId = FaceIdT;
    using VertexId = VertexIdT;
    using FaceHandle = VersionedHandle<FaceId, std::uint64_t>;
    using FaceRecord = TriangleFaceRecord<FaceId, VertexId>;
    using Stroke = SculptStroke<FaceId, VertexId>;
    using VertexEdge = std::pair<VertexId, VertexId>;
    using EdgeFaces = std::map<VertexEdge, std::vector<FaceHandle>>;
    using FaceAdjacency = std::map<FaceHandle, std::vector<FaceHandle>>;

    VersionedTriangleTopology() = default;

    explicit VersionedTriangleTopology(std::vector<FaceRecord> _initial_faces)
    {
        for (FaceRecord& face : _initial_faces)
        {
            face.generation = ++next_generation_;
            faces_.emplace(face.id, face);
        }
    }

    /**
     * Current versioned element handles, ordered by numeric face ID.
     */
    std::vector<FaceHandle> handles() const
    {
        std::vector<FaceHandle> result;
        result.reserve(faces_.size());
        for (const auto& [id, face] : faces_)
            result.push_back({ id, face.generation });
        return result;
    }

    const std::map<FaceId, FaceRecord>& faces() const
    {
        return faces_;
    }

    std::uint64_t topology_generation() const
    {
        return next_generation_;
    }

    bool contains(const FaceHandle& _handle) const
    {
        const auto it = faces_.find(_handle.id);
        return it != faces_.end() && it->second.generation == _handle.generation;
    }

    /**
     * Resolve a versioned handle. Throws if the ID is absent or if the handle
     * belongs to a deleted incarnation of a reused face ID.
     */
    const FaceRecord& face(const FaceHandle& _handle) const
    {
        const auto it = faces_.find(_handle.id);
        if (it == faces_.end() || it->second.generation != _handle.generation)
        {
            throw std::out_of_range(
                "VersionedTriangleTopology: stale or unknown face handle "
                "(face id was deleted or replaced).");
        }
        return it->second;
    }

    /**
     * Apply one fixed delete/insert sequence. Inserted records always receive
     * a new generation, even when their numeric face ID was used before.
     */
    void apply_stroke(const Stroke& _stroke)
    {
        for (const FaceId& id : _stroke.removed_face_ids)
            faces_.erase(id);

        for (const NewTriangleFace<FaceId, VertexId>& inserted : _stroke.inserted_faces)
        {
            FaceRecord record;
            record.id = inserted.id;
            record.vertices = inserted.vertices;
            record.generation = ++next_generation_;
            faces_[inserted.id] = std::move(record);
        }
    }

    /**
     * All undirected vertex edges used by current faces, sorted deterministically.
     */
    std::vector<VertexEdge> current_edges() const
    {
        std::vector<VertexEdge> edges;
        edges.reserve(faces_.size() * 3);
        for (const auto& [id, face] : faces_)
        {
            for (int i = 0; i < 3; ++i)
                edges.push_back(canonical_edge(face.vertices[i], face.vertices[(i + 1) % 3]));
        }
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        return edges;
    }

    /**
     * Map each undirected edge to the current versioned faces incident to it.
     * Face handles in each vector are ordered by face ID.
     */
    EdgeFaces edge_faces() const
    {
        EdgeFaces result;
        for (const auto& [id, face] : faces_)
        {
            const FaceHandle handle{ face.id, face.generation };
            for (int i = 0; i < 3; ++i)
            {
                const VertexEdge edge =
                    canonical_edge(face.vertices[i], face.vertices[(i + 1) % 3]);
                result[edge].push_back(handle);
            }
        }
        return result;
    }

    /**
     * Current face-to-face adjacency through shared vertex edges.
     * Repeated adjacency through degenerate/repeated edges is de-duplicated.
     */
    FaceAdjacency face_adjacency() const
    {
        FaceAdjacency adjacency;
        for (const FaceHandle& handle : handles())
            adjacency.emplace(handle, std::vector<FaceHandle>{});

        const EdgeFaces edge_to_faces = edge_faces();
        for (const auto& [edge, incident] : edge_to_faces)
        {
            for (const FaceHandle& face : incident)
            {
                for (const FaceHandle& neighbor : incident)
                {
                    if (face != neighbor)
                        adjacency[face].push_back(neighbor);
                }
            }
        }

        for (auto& [face, neighbors] : adjacency)
        {
            std::sort(neighbors.begin(), neighbors.end());
            neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
        }
        return adjacency;
    }

private:
    static VertexEdge canonical_edge(const VertexId& _a, const VertexId& _b)
    {
        return _a < _b ? VertexEdge{ _a, _b } : VertexEdge{ _b, _a };
    }

    std::map<FaceId, FaceRecord> faces_;
    std::uint64_t next_generation_ = 0;
};

/**
 * A TinyAD scalar problem whose element set is rebuilt atomically with a
 * topology update.
 *
 * The builder receives the current `ScalarFunction` and current element
 * handles. It should call `add_elements(...)` with a lambda that resolves the
 * versioned element handle through the live topology. After `set_element_handles`
 * or `rebuild`, the old objective terms and their sparse contributions are
 * destroyed; every gradient/Hessian evaluation therefore uses the new
 * handles and adjacency.
 *
 * The class is intentionally opt-in. Existing `TinyAD::scalar_function`,
 * `add_elements`, and handle types remain unchanged.
 */
template <
        int variable_dimension,
        typename PassiveT = double,
        typename VariableHandleT = int,
        typename ElementHandleT = int>
class DynamicScalarProblem
{
public:
    using Function = TinyAD::ScalarFunction<variable_dimension, PassiveT, VariableHandleT>;
    using Builder = std::function<void(Function&, const std::vector<ElementHandleT>&)>;
    using SparseMatrix = Eigen::SparseMatrix<PassiveT>;

    DynamicScalarProblem(
            std::vector<VariableHandleT> _variable_handles,
            std::vector<ElementHandleT> _element_handles,
            Builder _builder,
            const EvalSettings& _settings = EvalSettings())
        : variable_handles_(std::move(_variable_handles)),
          element_handles_(std::move(_element_handles)),
          builder_(std::move(_builder)),
          settings_(_settings)
    {
        rebuild();
    }

    /**
     * Rebuild the TinyAD function from the current variable/element handles.
     */
    void rebuild()
    {
        function_ = std::make_unique<Function>(variable_handles_, settings_);
        builder_(*function_, element_handles_);
    }

    void set_element_handles(std::vector<ElementHandleT> _element_handles)
    {
        element_handles_ = std::move(_element_handles);
        rebuild();
    }

    void set_variable_handles(std::vector<VariableHandleT> _variable_handles)
    {
        variable_handles_ = std::move(_variable_handles);
        rebuild();
    }

    const std::vector<VariableHandleT>& variable_handles() const
    {
        return variable_handles_;
    }

    const std::vector<ElementHandleT>& element_handles() const
    {
        return element_handles_;
    }

    const Function& function() const
    {
        return *function_;
    }

    Function& function()
    {
        return *function_;
    }

    Eigen::Index n_vars() const
    {
        return function_->n_vars;
    }

    Eigen::Index n_elements() const
    {
        return function_->n_elements;
    }

    /**
     * Copy scalar blocks from old variable slots to the current compact
     * handle layout. Handles absent from the old layout receive `_fill`.
     *
     * TinyAD identifies a handle's segment through `idx_from_handle(handle)`.
     * For ordinary integer handles this is the dense slot index.
     */
    static Eigen::VectorX<PassiveT> remap_x(
            const Eigen::VectorX<PassiveT>& _old_x,
            const std::vector<VariableHandleT>& _old_handles,
            const std::vector<VariableHandleT>& _new_handles,
            const PassiveT& _fill = PassiveT{0})
    {
        Eigen::VectorX<PassiveT> new_x =
            Eigen::VectorX<PassiveT>::Constant(
                variable_dimension * static_cast<Eigen::Index>(_new_handles.size()), _fill);

        for (const VariableHandleT& new_handle : _new_handles)
        {
            const auto old_it = std::find(_old_handles.begin(), _old_handles.end(), new_handle);
            if (old_it == _old_handles.end())
                continue;

            const Eigen::Index old_start =
                variable_dimension * idx_from_handle(*old_it);
            const Eigen::Index new_start =
                variable_dimension * idx_from_handle(new_handle);

            if (old_start + variable_dimension > _old_x.size() ||
                new_start + variable_dimension > new_x.size())
            {
                throw std::out_of_range("DynamicScalarProblem::remap_x: handle index out of range.");
            }

            for (int d = 0; d < variable_dimension; ++d)
                new_x[new_start + d] = _old_x[old_start + d];
        }
        return new_x;
    }

    Eigen::VectorX<PassiveT> x_from_data(
            std::function<Eigen::Vector<PassiveT, variable_dimension>(VariableHandleT)> _read) const
    {
        return function_->x_from_data(std::move(_read));
    }

    void x_to_data(
            const Eigen::VectorX<PassiveT>& _x,
            std::function<void(VariableHandleT, Eigen::Vector<PassiveT, variable_dimension>)> _write) const
    {
        function_->x_to_data(_x, std::move(_write));
    }

    PassiveT eval(const Eigen::VectorX<PassiveT>& _x) const
    {
        return function_->eval(_x);
    }

    void eval_with_gradient(
            const Eigen::VectorX<PassiveT>& _x,
            PassiveT& _f,
            Eigen::VectorX<PassiveT>& _g) const
    {
        function_->eval_with_gradient(_x, _f, _g);
    }

    std::tuple<PassiveT, Eigen::VectorX<PassiveT>>
    eval_with_gradient(const Eigen::VectorX<PassiveT>& _x) const
    {
        return function_->eval_with_gradient(_x);
    }

    void eval_with_derivatives(
            const Eigen::VectorX<PassiveT>& _x,
            PassiveT& _f,
            Eigen::VectorX<PassiveT>& _g,
            SparseMatrix& _H) const
    {
        function_->eval_with_derivatives(_x, _f, _g, _H);
    }

    std::tuple<PassiveT, Eigen::VectorX<PassiveT>, SparseMatrix>
    eval_with_derivatives(const Eigen::VectorX<PassiveT>& _x) const
    {
        return function_->eval_with_derivatives(_x);
    }

    SparseMatrix eval_hessian(const Eigen::VectorX<PassiveT>& _x) const
    {
        return function_->eval_hessian(_x);
    }

    EvalSettings& settings()
    {
        return settings_;
    }

    const EvalSettings& settings() const
    {
        return settings_;
    }

private:
    std::vector<VariableHandleT> variable_handles_;
    std::vector<ElementHandleT> element_handles_;
    Builder builder_;
    EvalSettings settings_;
    std::unique_ptr<Function> function_;
};

} // namespace dynamic_topology

} // namespace TinyAD
