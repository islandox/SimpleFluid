/**
 * @file MeshPartitioner.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief explicit template instantiations for MeshPartitioner class.
 * @version 0.1
 * @date 2026-05-29
 * 
 * @copyright Copyright (c) 2026
 * 
 */

#include "parallel/MeshPartitioner.hh"

#include "parallel/MeshPartitioner.tcc"
#include "parallel/CompositePartition.tcc"
#include "parallel/NativeMeshDistribution.tcc"
#include "parallel/NativeMeshDistributionHalo.tcc"

template class SimpleFluid::MeshPartitioner<SimpleFluid::TpetraTypes<>>;
