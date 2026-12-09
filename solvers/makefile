-include ../Make.user

ifndef MFEM_DIR
$(error MFEM_DIR is not set)
endif

ifndef SRC_DIR
$(error SRC_DIR is not set)
endif

include $(MFEM_DIR)/config/config.mk

BUILD_DIR := build

MESH_SRCS := \
	meshing/ppm.cpp \
	meshing/pixel_mesh.cpp \
	meshing/voxel_image.cpp

VOXEL_SRCS := voxel/lattice.cpp voxel/halo.cpp voxel/partition.cpp voxel/space.cpp voxel/reference.cpp voxel/voxel_operator.cpp
VOXEL_OBJS := $(VOXEL_SRCS:%.cpp=$(BUILD_DIR)/%.o)

GRAPH_SRCS := \
	graphs/voxel_graph.cpp \
	graphs/element_block_operator.cpp \
	graphs/galerkin_setup.cpp \
	graphs/stencil_prolongation.cpp \
	graphs/coarse_adjacency.cpp \
	graphs/voxel_coarsening.cpp \
	graphs/components.cpp \
	graphs/voxel_graph_hierarchy.cpp \
	graphs/root_rank_solver.cpp \
	graphs/cell_ownership.cpp

MESH_OBJS := $(MESH_SRCS:%.cpp=$(BUILD_DIR)/%.o)
GRAPH_OBJS := $(GRAPH_SRCS:%.cpp=$(BUILD_DIR)/%.o)

PROGRAMS := naive_solver graph_solver convert_voxel_parts partition_voxels

CXXFLAGS := $(MFEM_FLAGS) -I$(SRC_DIR)/voxel -I$(SRC_DIR)/meshing -I$(SRC_DIR)/graphs -MMD -MP

.PHONY: all clean

all: $(PROGRAMS)

naive_solver: $(BUILD_DIR)/naive_solver.o $(MESH_OBJS) $(MFEM_LIB_FILE)

graph_solver: $(BUILD_DIR)/graph_solver.o $(BUILD_DIR)/graphs/graph_polynomial_cycle.o $(MESH_OBJS) $(GRAPH_OBJS) $(VOXEL_OBJS) $(MFEM_LIB_FILE)

convert_voxel_parts: $(BUILD_DIR)/utilities/convert_voxel_parts.o $(BUILD_DIR)/voxel/partition.o $(MFEM_LIB_FILE)

partition_voxels: $(BUILD_DIR)/utilities/partition_voxels.o $(BUILD_DIR)/voxel/partition.o $(MFEM_LIB_FILE)

$(BUILD_DIR)/voxel_space_test: $(BUILD_DIR)/graphs/graph_polynomial_cycle.o $(BUILD_DIR)/tests/test_voxel_space.o $(BUILD_DIR)/tests/test_graph_coarsening.o $(VOXEL_OBJS) $(GRAPH_OBJS) $(MFEM_LIB_FILE)

$(PROGRAMS) $(BUILD_DIR)/voxel_space_test:
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS)

# library sources from SRC_DIR
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp $(MFEM_DIR)/config/config.mk
	@mkdir -p $(dir $@)
	$(MFEM_CXX) $(CXXFLAGS) -c $< -o $@

# solver drivers in this directory
$(BUILD_DIR)/%.o: %.cpp $(MFEM_DIR)/config/config.mk
	@mkdir -p $(dir $@)
	$(MFEM_CXX) $(CXXFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/*/*.d)

clean:
	rm -rf $(BUILD_DIR) $(PROGRAMS)
