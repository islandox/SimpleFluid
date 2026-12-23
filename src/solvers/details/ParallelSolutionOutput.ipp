/** @file ParallelSolutionOutput.ipp
 * @brief Collective output protocol shared by the fluid solvers and coupler.
 */
#pragma once

namespace SimpleFluid::detail
{

// A failed receive-buffer allocation must reach all peers before broadcast.
inline bool matches_root_text(const Teuchos::Comm<int>& comm, const std::string& text, int root_size)
{
    if (root_size == 0)
        return text.empty();
    auto root = collective_stage(comm, collective_peer_error("Parallel VTU buffer allocation failed on another rank."),
        [&] { return comm.getRank() == 0 ? text : std::string(static_cast<size_t>(root_size), '\0'); });
    Teuchos::broadcast(comm, 0, root_size, root.data());
    return root == text;
}

template<class MakeWriter>
void write_parallel_solution(const Teuchos::Comm<int>& comm, const std::string& filename,
    const SolutionOutputOptions& options, MakeWriter make_writer)
{
    const auto rank = comm.getRank();
    const auto rank_count = comm.getSize();
    if (rank_count <= 1)
    {
        const auto piece = VTUWriter::rank_piece_filename(filename, rank, rank_count);
        make_writer().write(piece, VTUWriter::Encoding::AppendedBinary);
        return;
    }

    const auto mask = static_cast<int>(options.include_sources) |
                      (static_cast<int>(options.include_material_properties) << 1) |
                      (static_cast<int>(options.include_reacting_gas_fields) << 2) |
                      (static_cast<int>(options.include_turbulence_fields) << 4) |
                      (static_cast<int>(options.include_free_surface_fields) << 5);
    std::array<long long, 2> root_arguments{static_cast<long long>(filename.size()), mask};
    Teuchos::broadcast(comm, 0, static_cast<int>(root_arguments.size()), root_arguments.data());
    if (root_arguments[0] < 0 || root_arguments[0] > std::numeric_limits<int>::max())
        throw std::invalid_argument("Parallel VTU filename is too long for MPI broadcast.");

    const int argument_mismatch =
        !matches_root_text(comm, filename, static_cast<int>(root_arguments[0])) || mask != root_arguments[1];
    int any_mismatch = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &argument_mismatch, &any_mismatch);
    if (any_mismatch)
        throw std::invalid_argument("Parallel VTU filename and output options must agree on every rank.");

    std::optional<VTUWriter> writer;
    std::string piece, schema;
    collective_stage(comm, collective_peer_error("VTU output preparation failed on another MPI rank."),
        [&]
        {
            piece = VTUWriter::rank_piece_filename(filename, rank, rank_count);
            writer.emplace(make_writer());
            schema = writer->cell_data_schema_key();
        });

    const int valid_size = schema.size() <= static_cast<size_t>(std::numeric_limits<int>::max());
    int all_valid = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &valid_size, &all_valid);
    if (!all_valid)
        throw std::invalid_argument("Parallel VTU CellData schema is too large for MPI broadcast.");
    int root_size = static_cast<int>(schema.size());
    Teuchos::broadcast(comm, 0, 1, &root_size);
    const int schema_mismatch = !matches_root_text(comm, schema, root_size);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &schema_mismatch, &any_mismatch);
    if (any_mismatch)
        throw std::invalid_argument(
            "Parallel VTU CellData names, types, and component counts must agree on every rank.");

    collective_stage(comm, collective_peer_error("A VTU piece failed to write on another MPI rank."),
        [&] { writer->write(piece, VTUWriter::Encoding::AppendedBinary); });
    collective_stage(comm, collective_peer_error("The PVTU index failed to write on another MPI rank."),
        [&]
        {
            if (rank != 0)
                return;
            std::vector<std::string> pieces;
            pieces.reserve(static_cast<size_t>(rank_count));
            for (int i = 0; i < rank_count; ++i)
                pieces.push_back(VTUWriter::rank_piece_filename(filename, i, rank_count));
            writer->write_parallel_index(VTUWriter::parallel_index_filename(filename), pieces);
        });
}

} // namespace SimpleFluid::detail
