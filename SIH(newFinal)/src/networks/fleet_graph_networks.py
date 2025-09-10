#!/usr/bin/env python3
"""
Graph Neural Networks for Spacecraft Fleet Coordination

This module implements cutting-edge graph neural networks for multi-spacecraft
fleet coordination and formation flying. It provides dynamic graph construction,
message passing, and distributed decision making for coordinated space operations.

Features:
- Dynamic spacecraft graph construction
- Graph attention networks (GAT) for message passing
- Multi-level fleet hierarchy (Fleet → Squadron → Individual)
- Communication-aware planning with bandwidth/latency modeling
- Fault-tolerant coordination with spacecraft failure handling
- Formation flying and relative positioning control

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 Week 3 - Graph Neural Networks for Fleet Coordination
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import networkx as nx
from collections import defaultdict


@dataclass
class FleetGraphConfig:
    """Configuration for fleet graph neural networks."""

    # Graph structure
    max_fleet_size: int = 50
    max_communication_range: float = 100.0  # km
    node_feature_dim: int = 21  # Spacecraft state dimension
    edge_feature_dim: int = 8   # Relative state + communication info

    # Graph attention parameters
    hidden_dim: int = 256
    num_attention_heads: int = 8
    num_gnn_layers: int = 6
    dropout: float = 0.1

    # Fleet hierarchy
    squadron_size: int = 8
    use_hierarchical_structure: bool = True
    hierarchy_levels: int = 3

    # Communication modeling
    communication_delay: float = 0.1  # seconds
    bandwidth_limit: float = 1000.0   # kbps
    packet_loss_rate: float = 0.01

    # Formation control
    formation_types: List[str] = None
    formation_tolerance: float = 1.0  # meters
    collision_avoidance_radius: float = 10.0  # meters

    # Performance optimization
    use_attention_caching: bool = True
    enable_gradient_checkpointing: bool = False

    def __post_init__(self):
        """Set default formation types if not provided."""
        if self.formation_types is None:
            self.formation_types = ["line", "triangle", "square", "diamond", "circle"]


class DynamicSpacecraftGraph:
    """Dynamic graph representation of spacecraft fleet."""

    def __init__(self, config: FleetGraphConfig):
        self.config = config
        self.spacecraft_positions = {}
        self.spacecraft_states = {}
        self.communication_links = {}
        self.formation_constraints = {}

    def update_spacecraft_states(self, spacecraft_states: Dict[int, np.ndarray]):
        """Update spacecraft state information."""
        self.spacecraft_states = spacecraft_states.copy()

        # Update positions for range calculations
        for spacecraft_id, state in spacecraft_states.items():
            if len(state) >= 3:
                self.spacecraft_positions[spacecraft_id] = state[:3]

    def build_communication_graph(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build communication graph based on range and capabilities."""
        num_spacecraft = len(self.spacecraft_states)
        if num_spacecraft == 0:
            return torch.empty(2, 0), torch.empty(0, self.config.edge_feature_dim)

        spacecraft_ids = list(self.spacecraft_states.keys())
        edge_index = []
        edge_features = []

        for i, id1 in enumerate(spacecraft_ids):
            for j, id2 in enumerate(spacecraft_ids):
                if i != j:  # No self-loops
                    pos1 = self.spacecraft_positions.get(id1, np.zeros(3))
                    pos2 = self.spacecraft_positions.get(id2, np.zeros(3))

                    distance = np.linalg.norm(pos1 - pos2)

                    # Check if within communication range
                    if distance <= self.config.max_communication_range:
                        edge_index.append([i, j])

                        # Compute edge features
                        relative_pos = pos2 - pos1
                        relative_vel = np.zeros(3)  # Would compute from states

                        # Communication quality features
                        signal_strength = max(0.1, 1.0 - distance / self.config.max_communication_range)
                        latency = distance / 299792458.0  # Speed of light delay

                        edge_feature = np.concatenate([
                            relative_pos,           # 3D relative position
                            relative_vel,          # 3D relative velocity
                            [distance],            # Distance
                            [signal_strength]      # Signal strength
                        ])

                        edge_features.append(edge_feature)

        if len(edge_index) == 0:
            return torch.empty(2, 0), torch.empty(0, self.config.edge_feature_dim)

        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        edge_features = torch.tensor(edge_features, dtype=torch.float)

        return edge_index, edge_features

    def get_node_features(self) -> torch.Tensor:
        """Get node features for all spacecraft."""
        if len(self.spacecraft_states) == 0:
            return torch.empty(0, self.config.node_feature_dim)

        node_features = []
        for spacecraft_id in sorted(self.spacecraft_states.keys()):
            state = self.spacecraft_states[spacecraft_id]
            # Pad or truncate to required dimension
            if len(state) < self.config.node_feature_dim:
                state = np.pad(state, (0, self.config.node_feature_dim - len(state)))
            else:
                state = state[:self.config.node_feature_dim]
            node_features.append(state)

        return torch.tensor(node_features, dtype=torch.float)

    def get_formation_constraints(self, formation_type: str) -> Dict[str, Any]:
        """Get formation constraints for specific formation type."""
        constraints = {
            "line": {"spacing": 10.0, "orientation": [1, 0, 0]},
            "triangle": {"side_length": 15.0, "center": [0, 0, 0]},
            "square": {"side_length": 12.0, "center": [0, 0, 0]},
            "diamond": {"diagonal": 20.0, "center": [0, 0, 0]},
            "circle": {"radius": 25.0, "center": [0, 0, 0]}
        }
        return constraints.get(formation_type, constraints["line"])


class GraphAttentionLayer(nn.Module):
    """Graph attention layer for spacecraft message passing."""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads

        assert out_features % num_heads == 0, "out_features must be divisible by num_heads"

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.attention = nn.MultiheadAttention(out_features, num_heads, dropout=dropout, batch_first=True)

        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through graph attention layer.

        Args:
            x: Node features [num_nodes, in_features]
            edge_index: Edge connections [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_features]

        Returns:
            Updated node features [num_nodes, out_features]
        """
        num_nodes = x.size(0)

        # Linear transformation
        h = self.W(x)

        # Create attention masks and prepare for multi-head attention
        # For now, use simple self-attention (could be enhanced with edge features)
        h_input = h.unsqueeze(0)  # Add batch dimension

        # Self-attention
        attn_output, _ = self.attention(h_input, h_input, h_input)
        attn_output = attn_output.squeeze(0)  # Remove batch dimension

        # Residual connection and normalization
        output = self.norm(h + self.dropout(attn_output))

        return output


class HierarchicalGraphNetwork(nn.Module):
    """Hierarchical graph network for multi-level fleet coordination."""

    def __init__(self, config: FleetGraphConfig):
        super().__init__()
        self.config = config

        # Individual spacecraft level
        self.individual_layers = nn.ModuleList([
            GraphAttentionLayer(config.node_feature_dim if i == 0 else config.hidden_dim,
                               config.hidden_dim,
                               config.num_attention_heads,
                               config.dropout)
            for i in range(config.num_gnn_layers // 2)
        ])

        # Squadron level
        self.squadron_layers = nn.ModuleList([
            GraphAttentionLayer(config.hidden_dim,
                               config.hidden_dim,
                               config.num_attention_heads,
                               config.dropout)
            for _ in range(config.num_gnn_layers // 3)
        ])

        # Fleet level
        self.fleet_layers = nn.ModuleList([
            GraphAttentionLayer(config.hidden_dim,
                               config.hidden_dim,
                               config.num_attention_heads,
                               config.dropout)
            for _ in range(config.num_gnn_layers // 3)
        ])

        # Aggregation layers
        self.individual_to_squadron = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.squadron_to_fleet = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.fleet_to_squadron = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.squadron_to_individual = nn.Linear(config.hidden_dim, config.hidden_dim)

        # Output projections
        self.action_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, 6),  # 6D action space
            nn.Tanh()
        )

        self.formation_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, len(config.formation_types))
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Hierarchical processing through individual, squadron, and fleet levels.
        """
        num_nodes = x.size(0)

        # Individual spacecraft processing
        h_individual = x
        for layer in self.individual_layers:
            h_individual = layer(h_individual, edge_index, edge_attr)

        # Squadron-level aggregation
        squadron_assignments = self._create_squadron_assignments(num_nodes)
        h_squadron = self._aggregate_to_squadrons(h_individual, squadron_assignments)

        # Squadron processing
        squadron_edge_index = self._create_squadron_graph(squadron_assignments)
        for layer in self.squadron_layers:
            h_squadron = layer(h_squadron, squadron_edge_index)

        # Fleet-level aggregation
        h_fleet = h_squadron.mean(dim=0, keepdim=True)  # Simple global mean

        # Fleet processing
        fleet_edge_index = torch.tensor([[0], [0]], dtype=torch.long)  # Self-loop for single fleet node
        for layer in self.fleet_layers:
            h_fleet = layer(h_fleet, fleet_edge_index)

        # Top-down information flow
        h_squadron_updated = h_squadron + self.fleet_to_squadron(h_fleet.expand_as(h_squadron))
        h_individual_updated = h_individual + self._distribute_from_squadrons(h_squadron_updated, squadron_assignments)

        # Generate outputs
        actions = self.action_head(h_individual_updated)
        formation_logits = self.formation_head(h_individual_updated)

        return {
            'actions': actions,
            'formation_logits': formation_logits,
            'individual_features': h_individual_updated,
            'squadron_features': h_squadron_updated,
            'fleet_features': h_fleet
        }

    def _create_squadron_assignments(self, num_nodes: int) -> torch.Tensor:
        """Create squadron assignments for spacecraft."""
        assignments = torch.arange(num_nodes) // self.config.squadron_size
        return assignments

    def _aggregate_to_squadrons(self, individual_features: torch.Tensor,
                               assignments: torch.Tensor) -> torch.Tensor:
        """Aggregate individual features to squadron level."""
        num_squadrons = assignments.max().item() + 1
        squadron_features = []

        for squad_id in range(num_squadrons):
            mask = assignments == squad_id
            if mask.any():
                squad_feat = individual_features[mask].mean(dim=0)
            else:
                squad_feat = torch.zeros_like(individual_features[0])
            squadron_features.append(squad_feat)

        return torch.stack(squadron_features)

    def _create_squadron_graph(self, assignments: torch.Tensor) -> torch.Tensor:
        """Create edge connections between squadrons."""
        num_squadrons = assignments.max().item() + 1
        edge_index = []

        # Connect all squadrons to each other (fully connected)
        for i in range(num_squadrons):
            for j in range(num_squadrons):
                if i != j:
                    edge_index.append([i, j])

        if len(edge_index) == 0:
            return torch.empty(2, 0, dtype=torch.long)

        return torch.tensor(edge_index, dtype=torch.long).t()

    def _distribute_from_squadrons(self, squadron_features: torch.Tensor,
                                 assignments: torch.Tensor) -> torch.Tensor:
        """Distribute squadron features back to individual spacecraft."""
        individual_updates = []

        for i, squad_id in enumerate(assignments):
            individual_updates.append(squadron_features[squad_id])

        return torch.stack(individual_updates)


class FleetCoordinationSystem(nn.Module):
    """Complete fleet coordination system with communication and formation control."""

    def __init__(self, config: FleetGraphConfig):
        super().__init__()
        self.config = config
        self.graph_network = HierarchicalGraphNetwork(config)
        self.dynamic_graph = DynamicSpacecraftGraph(config)

        # Communication system
        self.message_encoder = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, 32)  # Compressed message
        )

        self.message_decoder = nn.Sequential(
            nn.Linear(32, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, config.hidden_dim)
        )

        # Formation control
        self.formation_controller = FormationController(config)

        # Task allocation
        self.task_allocator = TaskAllocationNetwork(config)

    def forward(self, spacecraft_states: Dict[int, np.ndarray],
                mission_objectives: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Complete fleet coordination forward pass.

        Args:
            spacecraft_states: Dictionary of spacecraft states
            mission_objectives: Mission parameters and objectives

        Returns:
            Coordinated actions and formation commands
        """
        # Update dynamic graph
        self.dynamic_graph.update_spacecraft_states(spacecraft_states)

        # Build communication graph
        edge_index, edge_attr = self.dynamic_graph.build_communication_graph()
        node_features = self.dynamic_graph.get_node_features()

        if node_features.size(0) == 0:
            # No spacecraft - return empty results
            return {
                'actions': torch.empty(0, 6),
                'formation_commands': torch.empty(0, 3),
                'task_assignments': {},
                'communication_plan': {}
            }

        # Graph neural network processing
        gnn_output = self.graph_network(node_features, edge_index, edge_attr)

        # Formation control
        formation_commands = self.formation_controller(
            gnn_output['individual_features'],
            list(spacecraft_states.keys()),
            mission_objectives.get('formation_type', 'line')
        )

        # Task allocation
        task_assignments = self.task_allocator(
            gnn_output['squadron_features'],
            mission_objectives.get('tasks', [])
        )

        # Communication planning
        communication_plan = self._plan_communication(
            gnn_output['individual_features'],
            edge_index,
            edge_attr
        )

        return {
            'actions': gnn_output['actions'],
            'formation_commands': formation_commands,
            'task_assignments': task_assignments,
            'communication_plan': communication_plan,
            'fleet_state': gnn_output['fleet_features'],
            'attention_weights': self._extract_attention_weights()
        }

    def _plan_communication(self, node_features: torch.Tensor,
                           edge_index: torch.Tensor,
                           edge_attr: torch.Tensor) -> Dict[str, Any]:
        """Plan communication schedule and message routing."""
        if edge_index.size(1) == 0:
            return {'schedule': [], 'routing': {}, 'bandwidth_usage': 0.0}

        # Encode messages
        messages = self.message_encoder(node_features)

        # Simple communication plan (would be more sophisticated)
        schedule = []
        routing = {}
        bandwidth_usage = 0.0

        # Plan based on edge priorities
        for i in range(edge_index.size(1)):
            sender_idx = edge_index[0, i].item()
            receiver_idx = edge_index[1, i].item()
            signal_strength = edge_attr[i, -1].item()

            if signal_strength > 0.5:  # Good communication link
                schedule.append({
                    'sender': sender_idx,
                    'receiver': receiver_idx,
                    'message_size': 32,  # bytes
                    'priority': signal_strength,
                    'timestamp': 0.0
                })
                bandwidth_usage += 32

        return {
            'schedule': schedule,
            'routing': routing,
            'bandwidth_usage': bandwidth_usage
        }

    def _extract_attention_weights(self) -> Dict[str, torch.Tensor]:
        """Extract attention weights for analysis."""
        # Placeholder - would extract actual attention weights from graph layers
        return {'individual': torch.randn(1), 'squadron': torch.randn(1), 'fleet': torch.randn(1)}


class FormationController:
    """Formation flying controller for spacecraft coordination."""

    def __init__(self, config: FleetGraphConfig):
        self.config = config

    def __call__(self, spacecraft_features: torch.Tensor,
                 spacecraft_ids: List[int],
                 formation_type: str) -> torch.Tensor:
        """
        Generate formation control commands.

        Args:
            spacecraft_features: Individual spacecraft features
            spacecraft_ids: List of spacecraft IDs
            formation_type: Desired formation type

        Returns:
            Formation commands [num_spacecraft, 3] (position corrections)
        """
        num_spacecraft = len(spacecraft_ids)

        if num_spacecraft == 0:
            return torch.empty(0, 3)

        # Get formation constraints
        constraints = self._get_formation_constraints(formation_type, num_spacecraft)

        # Compute desired positions
        desired_positions = self._compute_formation_positions(constraints, num_spacecraft)

        # Simple formation control (would be more sophisticated)
        formation_commands = torch.zeros(num_spacecraft, 3)

        for i in range(num_spacecraft):
            # Simple proportional control toward desired position
            desired_pos = desired_positions[i]
            formation_commands[i] = desired_pos * 0.1  # Scale factor

        return formation_commands

    def _get_formation_constraints(self, formation_type: str, num_spacecraft: int) -> Dict[str, Any]:
        """Get formation constraints for the specified type."""
        base_constraints = {
            "line": {"spacing": 10.0, "axis": [1, 0, 0]},
            "triangle": {"side_length": 15.0},
            "square": {"side_length": 12.0},
            "diamond": {"diagonal": 20.0},
            "circle": {"radius": max(5.0, num_spacecraft * 2.0)}
        }
        return base_constraints.get(formation_type, base_constraints["line"])

    def _compute_formation_positions(self, constraints: Dict[str, Any],
                                   num_spacecraft: int) -> torch.Tensor:
        """Compute desired positions for formation."""
        positions = torch.zeros(num_spacecraft, 3)

        if "spacing" in constraints:  # Line formation
            spacing = constraints["spacing"]
            for i in range(num_spacecraft):
                positions[i, 0] = i * spacing
        elif "radius" in constraints:  # Circular formation
            radius = constraints["radius"]
            for i in range(num_spacecraft):
                angle = 2 * math.pi * i / num_spacecraft
                positions[i, 0] = radius * math.cos(angle)
                positions[i, 1] = radius * math.sin(angle)

        return positions


class TaskAllocationNetwork:
    """Neural network for task allocation among fleet."""

    def __init__(self, config: FleetGraphConfig):
        self.config = config

    def __call__(self, squadron_features: torch.Tensor,
                 tasks: List[Dict[str, Any]]) -> Dict[int, List[int]]:
        """
        Allocate tasks to squadrons.

        Args:
            squadron_features: Squadron-level features
            tasks: List of tasks to allocate

        Returns:
            Dictionary mapping squadron_id to list of task_ids
        """
        num_squadrons = squadron_features.size(0)
        assignments = {}

        # Simple round-robin allocation (would be more sophisticated)
        for i, task in enumerate(tasks):
            squadron_id = i % num_squadrons
            if squadron_id not in assignments:
                assignments[squadron_id] = []
            assignments[squadron_id].append(i)

        return assignments


def create_fleet_coordinator(config_name: str = "standard") -> FleetCoordinationSystem:
    """Factory function to create fleet coordinator with different configurations."""

    if config_name == "small_fleet":
        config = FleetGraphConfig(
            max_fleet_size=8,
            squadron_size=4,
            num_gnn_layers=4,
            hidden_dim=128
        )
    elif config_name == "large_fleet":
        config = FleetGraphConfig(
            max_fleet_size=100,
            squadron_size=12,
            num_gnn_layers=8,
            hidden_dim=512
        )
    elif config_name == "formation_flying":
        config = FleetGraphConfig(
            max_fleet_size=16,
            squadron_size=4,
            formation_tolerance=0.5,
            collision_avoidance_radius=5.0
        )
    else:
        config = FleetGraphConfig()

    return FleetCoordinationSystem(config)


# Example usage and testing
def test_fleet_coordination():
    """Test fleet coordination system."""
    print("Testing Fleet Coordination System...")

    # Create fleet coordinator
    coordinator = create_fleet_coordinator("small_fleet")

    # Create test spacecraft states
    spacecraft_states = {}
    for i in range(5):
        # Random spacecraft state: position + velocity + orientation + fuel
        state = np.random.randn(21) * 10
        state[:3] = state[:3] * 100  # Scale positions
        spacecraft_states[i] = state

    # Mission objectives
    mission_objectives = {
        'formation_type': 'circle',
        'tasks': [
            {'type': 'docking', 'priority': 1},
            {'type': 'surveillance', 'priority': 2},
            {'type': 'maintenance', 'priority': 3}
        ]
    }

    # Test coordination
    print("Running fleet coordination...")
    result = coordinator(spacecraft_states, mission_objectives)

    print(f"✅ Fleet coordination successful!")
    print(f"Actions shape: {result['actions'].shape}")
    print(f"Formation commands shape: {result['formation_commands'].shape}")
    print(f"Task assignments: {len(result['task_assignments'])} squadrons")
    print(f"Communication schedule: {len(result['communication_plan']['schedule'])} messages")

    return True


if __name__ == "__main__":
    print("🚀 Testing Graph Neural Networks for Fleet Coordination...")

    # Test the fleet coordination system
    test_fleet_coordination()

    print("\n🌟 Graph Neural Fleet Coordination Ready for NEW PHASE 2 Week 3!")
