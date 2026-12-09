-include Make.user

ifndef MFEM_DIR
$(error MFEM_DIR is not set)
endif

SRC_DIR ?= $(CURDIR)

include $(MFEM_DIR)/config/config.mk

BUILD_DIR := build

VOXEL_SRCS := voxel/lattice.cpp voxel/exchange.cpp voxel/partition.cpp voxel/space.cpp voxel/voxel_operator.cpp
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
	graphs/cell_ownership.cpp

GRAPH_OBJS := $(GRAPH_SRCS:%.cpp=$(BUILD_DIR)/%.o)

SOLVER_SRCS := solvers/polynomial_multigrid.cpp solvers/coarse_solver.cpp solvers/root_rank_solver.cpp
SOLVER_OBJS := $(SOLVER_SRCS:%.cpp=$(BUILD_DIR)/%.o)

PROGRAMS := graph_solver utilities/convert_voxel_parts utilities/partition_voxels

CXXFLAGS := $(MFEM_FLAGS) -I$(SRC_DIR)/voxel -I$(SRC_DIR)/meshing -I$(SRC_DIR)/graphs -I$(SRC_DIR)/solvers -MMD -MP

.PHONY: all clean

all: $(PROGRAMS)

graph_solver: $(BUILD_DIR)/graph_solver.o $(SOLVER_OBJS) $(BUILD_DIR)/meshing/voxel_image.o $(GRAPH_OBJS) $(VOXEL_OBJS) $(MFEM_LIB_FILE)

utilities/convert_voxel_parts: $(BUILD_DIR)/utilities/convert_voxel_parts.o $(BUILD_DIR)/voxel/partition.o $(MFEM_LIB_FILE)

utilities/partition_voxels: $(BUILD_DIR)/utilities/partition_voxels.o $(BUILD_DIR)/voxel/partition.o $(MFEM_LIB_FILE)

$(BUILD_DIR)/voxel_space_test: $(SOLVER_OBJS) $(BUILD_DIR)/tests/test_voxel_space.o $(BUILD_DIR)/tests/test_graph_coarsening.o $(VOXEL_OBJS) $(GRAPH_OBJS) $(MFEM_LIB_FILE)

$(PROGRAMS) $(BUILD_DIR)/voxel_space_test:
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp $(MFEM_DIR)/config/config.mk
	@mkdir -p $(dir $@)
	$(MFEM_CXX) $(CXXFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/*/*.d)

clean:
	rm -rf $(BUILD_DIR) $(PROGRAMS)
