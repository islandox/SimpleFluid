/** @file NativeMeshPacket.cc
 * @brief Encode and validate the native cell, face and node records exchanged during partitioning.
 */
#include "parallel/NativeMeshDistributionDetail.hh"

#include <algorithm>

namespace SimpleFluid::native_partition_detail
{
void Writer::ids(const std::vector<ID>& values)
{
    scalar<std::uint64_t>(values.size());
    for (auto value : values)
        scalar(value);
}

void Writer::vector(const Data::Vec3& value)
{
    for (int axis = 0; axis < 3; ++axis)
        scalar(value.component(axis));
}

void Writer::node(const Data::Node& value)
{
    scalar(value.id);
    scalar(value.algebraic_id);
    vector(value.coordinates);
}

void Writer::face(const Data::Face& value)
{
    scalar(value.id);
    scalar(value.algebraic_id);
    ids(value.node_ids);
    scalar(value.owner);
    scalar(value.neighbor);
    scalar<std::int32_t>(value.boundary_id);
    vector(value.center);
    vector(value.normal_from_owner);
    scalar(value.area);
}

void Writer::cell(const Data::Cell& value)
{
    scalar(value.id);
    scalar(value.algebraic_id);
    scalar<std::int32_t>(static_cast<int>(value.type));
    ids(value.node_ids);
    ids(value.face_ids);
    vector(value.center);
    scalar(value.volume);
}

void Writer::blob(const Bytes& value)
{
    scalar<std::uint64_t>(value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

std::vector<ID> Reader::ids()
{
    const auto count = scalar<std::uint64_t>();
    if (count > (bytes.size() - offset) / sizeof(ID))
        throw std::invalid_argument("Invalid native ID count.");
    std::vector<ID> values;
    values.reserve(count);
    for (std::uint64_t i = 0; i < count; ++i)
        values.push_back(scalar<ID>());
    return values;
}

Data::Vec3 Reader::vector()
{
    Data::Vec3 value{};
    for (int axis = 0; axis < 3; ++axis)
        value.component(axis) = scalar<real_t>();
    return value;
}

Data::Node Reader::node()
{
    Data::Node value;
    value.id = scalar<ID>();
    value.algebraic_id = scalar<ID>();
    value.coordinates = vector();
    return value;
}

Data::Face Reader::face()
{
    Data::Face value;
    value.id = scalar<ID>();
    value.algebraic_id = scalar<ID>();
    value.node_ids = ids();
    value.owner = scalar<ID>();
    value.neighbor = scalar<ID>();
    value.boundary_id = scalar<std::int32_t>();
    value.center = vector();
    value.normal_from_owner = vector();
    value.area = scalar<real_t>();
    return value;
}

Data::Cell Reader::cell()
{
    Data::Cell value;
    value.id = scalar<ID>();
    value.algebraic_id = scalar<ID>();
    value.type = static_cast<MeshUtils::CellType>(scalar<std::int32_t>());
    value.node_ids = ids();
    value.face_ids = ids();
    value.center = vector();
    value.volume = scalar<real_t>();
    return value;
}

Bytes Reader::blob()
{
    const auto count = scalar<std::uint64_t>();
    if (count > bytes.size() - offset)
        throw std::invalid_argument("Invalid native mesh blob length.");
    Bytes value(bytes.begin() + offset, bytes.begin() + offset + count);
    offset += count;
    return value;
}

Bytes packet(const Data& data)
{
    Writer out;
    out.cell(data.cells.at(0));
    out.scalar<std::uint64_t>(data.faces.size());
    for (const auto& value : data.faces)
        out.face(value);
    out.scalar<std::uint64_t>(data.nodes.size());
    for (const auto& value : data.nodes)
        out.node(value);
    return std::move(out.bytes);
}
Data unpack(const Bytes& bytes)
{
    Reader in{bytes};
    Data data;
    data.cells.push_back(in.cell());
    auto count = in.scalar<std::uint64_t>();
    if (count > bytes.size())
        throw std::invalid_argument("Invalid native face count.");
    for (std::uint64_t i = 0; i < count; ++i)
        data.faces.push_back(in.face());
    count = in.scalar<std::uint64_t>();
    if (count > bytes.size())
        throw std::invalid_argument("Invalid native node count.");
    for (std::uint64_t i = 0; i < count; ++i)
        data.nodes.push_back(in.node());
    if (!in.done())
        throw std::invalid_argument("Trailing native mesh bytes.");
    return data;
}

void agree_shared_entities(const std::vector<Bytes>& incoming, OwnerRanks& directory_node_owners)
{
    std::map<std::vector<ID>, Bytes> face_records;
    std::map<std::vector<ID>, std::set<ID>> face_incidence;
    std::map<std::pair<SharedEntityRecord, ID>, ID> ordinal_records;
    std::unordered_map<ID, std::vector<ID>> face_keys;
    std::unordered_map<ID, Bytes> node_records;
    for (const auto& bytes : incoming)
    {
        Reader reader{bytes};
        while (!reader.done())
        {
            const auto kind = reader.scalar<SharedEntityRecord>();
            if (kind == SharedEntityRecord::FaceIncidence || kind == SharedEntityRecord::FaceIdentity)
            {
                const auto face = reader.face();
                auto key = face.node_ids;
                std::sort(key.begin(), key.end());
                auto canonical = face;
                canonical.algebraic_id = algebraic(face.id, face.algebraic_id);
                Writer writer;
                writer.face(canonical);
                if (kind == SharedEntityRecord::FaceIncidence)
                {
                    face_incidence[key].insert(reader.scalar<ID>());
                    const auto [it, inserted] = face_records.emplace(key, writer.bytes);
                    if (!inserted && it->second != writer.bytes)
                        throw std::invalid_argument("Inconsistent shared source face.");
                }
                else
                {
                    const auto [known, new_id] = face_keys.emplace(face.id, key);
                    if (!new_id && known->second != key)
                        throw std::invalid_argument("Source face ID reused for different topology.");
                }
            }
            else if (kind == SharedEntityRecord::CellOrdinal || kind == SharedEntityRecord::FaceOrdinal ||
                     kind == SharedEntityRecord::NodeOrdinal)
            {
                const auto ordinal = reader.scalar<ID>(), source_id = reader.scalar<ID>();
                const auto [it, inserted] = ordinal_records.emplace(std::make_pair(kind, ordinal), source_id);
                if (!inserted && it->second != source_id)
                    throw std::invalid_argument("Native algebraic ordinal reused for distinct source entities.");
            }
            else if (kind == SharedEntityRecord::Node)
            {
                const auto node = reader.node();
                const int owner = reader.scalar<std::int32_t>();
                Writer writer;
                auto canonical = node;
                canonical.algebraic_id = algebraic(node.id, node.algebraic_id);
                writer.node(canonical);
                const auto [it, inserted] = node_records.emplace(node.id, writer.bytes);
                if (!inserted && it->second != writer.bytes)
                    throw std::invalid_argument("Inconsistent shared source node.");
                const auto [where, first] = directory_node_owners.emplace(node.id, owner);
                if (!first)
                    where->second = std::min(where->second, owner);
            }
        }
    }
    for (const auto& [key, bytes] : face_records)
    {
        Reader reader{bytes};
        const auto face = reader.face();
        std::set<ID> expected{face.owner};
        if (face.neighbor != Data::invalid_id)
            expected.insert(face.neighbor);
        if (face_incidence.at(key) != expected)
            throw std::invalid_argument("Source face is absent from an incident source cell.");
    }
}
} // namespace SimpleFluid::native_partition_detail
