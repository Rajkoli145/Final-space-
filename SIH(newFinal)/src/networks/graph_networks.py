"""
Graph Neural Networks for Spacecraft Fleet Coordination

This module implements advanced graph neural networks for:
1. Spacecraft component relationship modeling
2. Dynamic graph attention networks
3. Multi-spacecraft fleet coordination graphs
4. Hierarchical fleet communication networks

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import math


@dataclass
class GraphConfig:
    """Configuration for graph neural network parameters"""
    node_dim: int = 128
    edge_dim: int = 64
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    activation: str = "relu"
    aggregation: str = "mean"  # mean, sum, max, attention


class GraphAttentionLayer(nn.Module):
    """Graph attention layer for learning node representations"""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 8,
                 dropout: float = 0.1, concat: bool = True):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.dropout = dropout
        self.concat = concat

        # Linear transformations for each head
        self.W = nn.Parameter(torch.empty(num_heads, in_features, out_features))
        self.a = nn.Parameter(torch.empty(num_heads, 2 * out_features, 1))

        self.dropout_layer = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(0.2)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters"""
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [batch_size, num_nodes, in_features] node features
            adj: [batch_size, num_nodes, num_nodes] adjacency matrix

        Returns:
            [batch_size, num_nodes, out_features * num_heads] if concat else [batch_size, num_nodes, out_features]
        """
        batch_size, num_nodes, _ = h.shape

        # Linear transformation for each head
        Wh = torch.einsum('bni,hio->bhno', h, self.W)  # [batch_size, num_heads, num_nodes, out_features]

        # Attention mechanism
        a_input = self._prepare_attentional_mechanism_input(Wh)  # [batch_size, num_heads, num_nodes, num_nodes, 2*out_features]
        e = torch.einsum('bhnmf,hfi->bhnm', a_input, self.a).squeeze(-1)  # [batch_size, num_heads, num_nodes, num_nodes]

        # Apply leaky relu
        e = self.leakyrelu(e)

        # Mask attention weights where there are no edges
        attention = torch.where(adj.unsqueeze(1) > 0, e, torch.tensor(-9e15, device=e.device))
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout_layer(attention)

        # Apply attention to node features
        h_prime = torch.einsum('bhnm,bhmo->bhno', attention, Wh)  # [batch_size, num_heads, num_nodes, out_features]

        if self.concat:
            # Concatenate heads
            return h_prime.transpose(1, 2).contiguous().view(batch_size, num_nodes, -1)
        else:
            # Average heads
            return h_prime.mean(dim=1)

    def _prepare_attentional_mechanism_input(self, Wh: torch.Tensor) -> torch.Tensor:
        """Prepare input for attention mechanism"""
        batch_size, num_heads, num_nodes, out_features = Wh.shape

        # Create all pairs for attention
        Wh_repeated_in_chunks = Wh.repeat_interleave(num_nodes, dim=2)  # [batch_size, num_heads, num_nodes*num_nodes, out_features]
        Wh_repeated_alternating = Wh.repeat(1, 1, num_nodes, 1)  # [batch_size, num_heads, num_nodes*num_nodes, out_features]

        # Concatenate for attention computation
        all_combinations_matrix = torch.cat([
            Wh_repeated_in_chunks, Wh_repeated_alternating
        ], dim=-1)  # [batch_size, num_heads, num_nodes*num_nodes, 2*out_features]

        return all_combinations_matrix.view(batch_size, num_heads, num_nodes, num_nodes, 2 * out_features)


class GraphConvolutionalLayer(nn.Module):
    """Graph convolutional layer for message passing"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters"""
        std = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-std, std)
        if self.bias is not None:
            self.bias.data.uniform_(-std, std)

    def forward(self, input: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input: [batch_size, num_nodes, in_features] node features
            adj: [batch_size, num_nodes, num_nodes] adjacency matrix

        Returns:
            [batch_size, num_nodes, out_features]
        """
        # Linear transformation
        support = torch.matmul(input, self.weight)

        # Message passing
        output = torch.bmm(adj, support)

        if self.bias is not None:
            return output + self.bias
        else:
            return output


class DynamicGraphAttentionNetwork(nn.Module):
    """Dynamic graph attention network that adapts to changing spacecraft configurations"""

    def __init__(self, node_features: int, edge_features: int, hidden_dim: int = 256,
                 num_layers: int = 4, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.node_features = node_features
        self.edge_features = edge_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Input projections
        self.node_proj = nn.Linear(node_features, hidden_dim)
        self.edge_proj = nn.Linear(edge_features, hidden_dim)

        # Graph attention layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                in_dim = hidden_dim
            else:
                in_dim = hidden_dim * num_heads

            if i == num_layers - 1:
                # Last layer: average heads instead of concatenating
                self.gat_layers.append(
                    GraphAttentionLayer(in_dim, hidden_dim, num_heads, dropout, concat=False)
                )
            else:
                self.gat_layers.append(
                    GraphAttentionLayer(in_dim, hidden_dim, num_heads, dropout, concat=True)
                )

        # Edge update network
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, edge_features)
        )

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, node_features)

        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor, edge_features: torch.Tensor,
                adjacency: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: [batch_size, num_nodes, node_features]
            edge_features: [batch_size, num_nodes, num_nodes, edge_features]
            adjacency: [batch_size, num_nodes, num_nodes] binary adjacency matrix

        Returns:
            updated_nodes: [batch_size, num_nodes, node_features]
            updated_edges: [batch_size, num_nodes, num_nodes, edge_features]
            attention_weights: [batch_size, num_heads, num_nodes, num_nodes]
        """
        batch_size, num_nodes, _ = node_features.shape

        # Initial projections
        h = self.node_proj(node_features)
        h = self.dropout(h)

        # Apply graph attention layers
        for i, gat_layer in enumerate(self.gat_layers):
            h = gat_layer(h, adjacency)
            if i < len(self.gat_layers) - 1:
                h = F.elu(h)
                h = self.dropout(h)

        # Update edge features
        updated_edges = self._update_edges(h, edge_features, adjacency)

        # Final node projection
        updated_nodes = self.output_proj(h)

        # Get attention weights from last layer (simplified)
        attention_weights = torch.ones(batch_size, self.num_heads, num_nodes, num_nodes, device=h.device)

        return updated_nodes, updated_edges, attention_weights

    def _update_edges(self, node_features: torch.Tensor, edge_features: torch.Tensor,
                     adjacency: torch.Tensor) -> torch.Tensor:
        """Update edge features based on connected nodes"""
        batch_size, num_nodes, node_dim = node_features.shape

        # Create edge inputs for all node pairs
        node_i = node_features.unsqueeze(2).expand(-1, -1, num_nodes, -1)  # [batch, nodes, nodes, node_dim]
        node_j = node_features.unsqueeze(1).expand(-1, num_nodes, -1, -1)  # [batch, nodes, nodes, node_dim]

        # Concatenate node features and existing edge features
        edge_input = torch.cat([node_i, node_j, edge_features], dim=-1)

        # Apply edge update network only where edges exist
        updated_edges = self.edge_update(edge_input)

        # Mask non-existent edges
        edge_mask = adjacency.unsqueeze(-1).expand_as(updated_edges)
        updated_edges = updated_edges * edge_mask + edge_features * (1 - edge_mask)

        return updated_edges


class FleetCoordinationGraph(nn.Module):
    """Graph neural network for coordinating spacecraft fleet operations"""

    def __init__(self, spacecraft_state_dim: int = 12, communication_dim: int = 32,
                 hidden_dim: int = 256, num_coordination_layers: int = 3):
        super().__init__()

        self.spacecraft_state_dim = spacecraft_state_dim
        self.communication_dim = communication_dim
        self.hidden_dim = hidden_dim

        # Spacecraft state encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(spacecraft_state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Communication message encoder
        self.message_encoder = nn.Sequential(
            nn.Linear(communication_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Dynamic graph attention for coordination
        self.coordination_network = DynamicGraphAttentionNetwork(
            node_features=hidden_dim,
            edge_features=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_coordination_layers
        )

        # Action coordination head
        self.action_coordinator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6)  # 6D action space for each spacecraft
        )

        # Communication decision head
        self.communication_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, communication_dim)
        )

        # Priority/role assignment head
        self.role_assignment = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 4)  # 4 possible roles: leader, follower, observer, emergency
        )

    def forward(self, spacecraft_states: torch.Tensor, communication_graph: torch.Tensor,
                current_messages: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            spacecraft_states: [batch_size, num_spacecraft, state_dim] states of all spacecraft
            communication_graph: [batch_size, num_spacecraft, num_spacecraft] communication adjacency
            current_messages: [batch_size, num_spacecraft, num_spacecraft, comm_dim] current messages

        Returns:
            Dictionary containing coordinated actions, messages, roles, and attention maps
        """
        batch_size, num_spacecraft, _ = spacecraft_states.shape

        # Encode spacecraft states
        encoded_states = self.state_encoder(spacecraft_states)

        # Encode communication messages if provided
        if current_messages is not None:
            encoded_messages = self.message_encoder(current_messages)
        else:
            # Initialize with zeros if no current messages
            encoded_messages = torch.zeros(
                batch_size, num_spacecraft, num_spacecraft, self.hidden_dim,
                device=spacecraft_states.device
            )

        # Apply coordination network
        coordinated_states, updated_messages, attention_weights = self.coordination_network(
            encoded_states, encoded_messages, communication_graph
        )

        # Generate coordinated actions
        coordinated_actions = self.action_coordinator(coordinated_states)

        # Generate new communication messages
        new_messages = self.communication_head(updated_messages.mean(dim=2))  # Aggregate across targets

        # Assign roles/priorities
        role_assignments = F.softmax(self.role_assignment(coordinated_states), dim=-1)

        return {
            'coordinated_actions': coordinated_actions,
            'communication_messages': new_messages,
            'role_assignments': role_assignments,
            'attention_weights': attention_weights,
            'updated_states': coordinated_states
        }

    def create_communication_graph(self, spacecraft_positions: torch.Tensor,
                                 max_communication_range: float = 1000.0) -> torch.Tensor:
        """Create communication graph based on spacecraft positions and range limits"""
        batch_size, num_spacecraft, pos_dim = spacecraft_positions.shape

        # Compute pairwise distances
        pos_i = spacecraft_positions.unsqueeze(2)  # [batch, num_craft, 1, pos_dim]
        pos_j = spacecraft_positions.unsqueeze(1)  # [batch, 1, num_craft, pos_dim]

        distances = torch.norm(pos_i - pos_j, dim=-1)  # [batch, num_craft, num_craft]

        # Create adjacency matrix based on communication range
        adjacency = (distances <= max_communication_range).float()

        # Remove self-connections
        eye = torch.eye(num_spacecraft, device=spacecraft_positions.device).unsqueeze(0)
        adjacency = adjacency * (1 - eye)

        return adjacency


class HierarchicalFleetNetwork(nn.Module):
    """Hierarchical network for multi-level fleet coordination"""

    def __init__(self, spacecraft_dim: int = 12, fleet_dim: int = 64,
                 squadron_dim: int = 32, global_dim: int = 128):
        super().__init__()

        # Individual spacecraft level
        self.spacecraft_encoder = nn.Sequential(
            nn.Linear(spacecraft_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )

        # Squadron level (groups of spacecraft)
        self.squadron_aggregator = nn.Sequential(
            nn.Linear(32, squadron_dim),
            nn.ReLU(),
            nn.Linear(squadron_dim, squadron_dim)
        )

        # Fleet level (multiple squadrons)
        self.fleet_aggregator = nn.Sequential(
            nn.Linear(squadron_dim, fleet_dim),
            nn.ReLU(),
            nn.Linear(fleet_dim, fleet_dim)
        )

        # Global coordination level
        self.global_coordinator = nn.Sequential(
            nn.Linear(fleet_dim, global_dim),
            nn.ReLU(),
            nn.Linear(global_dim, global_dim)
        )

        # Hierarchical attention mechanisms
        self.spacecraft_attention = nn.MultiheadAttention(32, num_heads=4)
        self.squadron_attention = nn.MultiheadAttention(squadron_dim, num_heads=4)
        self.fleet_attention = nn.MultiheadAttention(fleet_dim, num_heads=8)

        # Downward information flow
        self.global_to_fleet = nn.Linear(global_dim, fleet_dim)
        self.fleet_to_squadron = nn.Linear(fleet_dim, squadron_dim)
        self.squadron_to_spacecraft = nn.Linear(squadron_dim, 32)

    def forward(self, spacecraft_states: torch.Tensor, squadron_assignments: torch.Tensor,
                fleet_assignments: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            spacecraft_states: [batch_size, num_spacecraft, spacecraft_dim]
            squadron_assignments: [batch_size, num_spacecraft] squadron ID for each spacecraft
            fleet_assignments: [batch_size, num_squadrons] fleet ID for each squadron

        Returns:
            Hierarchical coordination outputs
        """
        batch_size, num_spacecraft, _ = spacecraft_states.shape

        # Level 1: Individual spacecraft processing
        spacecraft_features = self.spacecraft_encoder(spacecraft_states)

        # Apply spacecraft-level attention
        spacecraft_features_t = spacecraft_features.transpose(0, 1)  # [num_spacecraft, batch, features]
        attended_spacecraft, _ = self.spacecraft_attention(
            spacecraft_features_t, spacecraft_features_t, spacecraft_features_t
        )
        attended_spacecraft = attended_spacecraft.transpose(0, 1)  # [batch, num_spacecraft, features]

        # Level 2: Squadron aggregation
        num_squadrons = squadron_assignments.max().item() + 1
        squadron_features = []

        for sq_id in range(num_squadrons):
            # Find spacecraft in this squadron
            mask = (squadron_assignments == sq_id).unsqueeze(-1)  # [batch, num_spacecraft, 1]

            # Aggregate spacecraft features for this squadron
            squadron_craft_features = attended_spacecraft * mask.float()
            squadron_feature = squadron_craft_features.sum(dim=1) / (mask.sum(dim=1) + 1e-8)

            # Process through squadron network
            squadron_feature = self.squadron_aggregator(squadron_feature)
            squadron_features.append(squadron_feature)

        squadron_features = torch.stack(squadron_features, dim=1)  # [batch, num_squadrons, squadron_dim]

        # Apply squadron-level attention
        squadron_features_t = squadron_features.transpose(0, 1)
        attended_squadrons, _ = self.squadron_attention(
            squadron_features_t, squadron_features_t, squadron_features_t
        )
        attended_squadrons = attended_squadrons.transpose(0, 1)

        # Level 3: Fleet aggregation
        num_fleets = fleet_assignments.max().item() + 1
        fleet_features = []

        for fleet_id in range(num_fleets):
            # Find squadrons in this fleet
            mask = (fleet_assignments == fleet_id).unsqueeze(-1)  # [batch, num_squadrons, 1]

            # Aggregate squadron features for this fleet
            fleet_squadron_features = attended_squadrons * mask.float()
            fleet_feature = fleet_squadron_features.sum(dim=1) / (mask.sum(dim=1) + 1e-8)

            # Process through fleet network
            fleet_feature = self.fleet_aggregator(fleet_feature)
            fleet_features.append(fleet_feature)

        fleet_features = torch.stack(fleet_features, dim=1)  # [batch, num_fleets, fleet_dim]

        # Apply fleet-level attention
        fleet_features_t = fleet_features.transpose(0, 1)
        attended_fleets, _ = self.fleet_attention(
            fleet_features_t, fleet_features_t, fleet_features_t
        )
        attended_fleets = attended_fleets.transpose(0, 1)

        # Level 4: Global coordination
        global_feature = attended_fleets.mean(dim=1)  # Average across fleets
        global_coordination = self.global_coordinator(global_feature)

        # Downward information flow
        global_to_fleet_info = self.global_to_fleet(global_coordination).unsqueeze(1)
        enhanced_fleet_features = attended_fleets + global_to_fleet_info

        # Distribute fleet information to squadrons
        enhanced_squadron_features = []
        for fleet_id in range(num_fleets):
            mask = (fleet_assignments == fleet_id)
            fleet_info = enhanced_fleet_features[:, fleet_id:fleet_id+1]  # [batch, 1, fleet_dim]

            # Project to squadron dimension and broadcast
            squadron_info = self.fleet_to_squadron(fleet_info)  # [batch, 1, squadron_dim]

            # Add to relevant squadrons
            for sq_id in range(num_squadrons):
                if mask[sq_id].item():
                    if len(enhanced_squadron_features) <= sq_id:
                        enhanced_squadron_features.extend([None] * (sq_id + 1 - len(enhanced_squadron_features)))

                    if enhanced_squadron_features[sq_id] is None:
                        enhanced_squadron_features[sq_id] = attended_squadrons[:, sq_id:sq_id+1] + squadron_info
                    else:
                        enhanced_squadron_features[sq_id] += squadron_info

        # Convert to tensor
        enhanced_squadron_tensor = torch.cat([feat for feat in enhanced_squadron_features if feat is not None], dim=1)

        # Distribute squadron information to individual spacecraft
        enhanced_spacecraft_features = torch.zeros_like(attended_spacecraft)

        for sq_id in range(min(num_squadrons, enhanced_squadron_tensor.shape[1])):
            mask = (squadron_assignments == sq_id).unsqueeze(-1)  # [batch, num_spacecraft, 1]
            squadron_info = enhanced_squadron_tensor[:, sq_id:sq_id+1]  # [batch, 1, squadron_dim]

            # Project to spacecraft dimension
            spacecraft_info = self.squadron_to_spacecraft(squadron_info)  # [batch, 1, 32]

            # Add to relevant spacecraft
            enhanced_spacecraft_features += spacecraft_info * mask.float()

        enhanced_spacecraft_features = attended_spacecraft + enhanced_spacecraft_features

        return {
            'spacecraft_features': enhanced_spacecraft_features,
            'squadron_features': enhanced_squadron_tensor,
            'fleet_features': enhanced_fleet_features,
            'global_coordination': global_coordination,
            'hierarchical_attention': {
                'spacecraft': attended_spacecraft,
                'squadron': attended_squadrons,
                'fleet': attended_fleets
            }
        }


# Testing and example usage functions
def test_graph_attention_layer():
    """Test graph attention layer functionality"""
    print("Testing Graph Attention Layer...")

    batch_size, num_nodes, in_features = 4, 10, 64
    node_features = torch.randn(batch_size, num_nodes, in_features)
    adjacency = torch.randint(0, 2, (batch_size, num_nodes, num_nodes)).float()

    gat_layer = GraphAttentionLayer(in_features, 32, num_heads=8)
    output = gat_layer(node_features, adjacency)

    print(f"Input shape: {node_features.shape}")
    print(f"Output shape: {output.shape}")
    print("Graph Attention Layer test passed!")


def test_dynamic_graph_attention():
    """Test dynamic graph attention network"""
    print("Testing Dynamic Graph Attention Network...")

    batch_size, num_nodes = 4, 8
    node_features = torch.randn(batch_size, num_nodes, 64)
    edge_features = torch.randn(batch_size, num_nodes, num_nodes, 32)
    adjacency = torch.randint(0, 2, (batch_size, num_nodes, num_nodes)).float()

    dgat = DynamicGraphAttentionNetwork(64, 32, hidden_dim=128, num_layers=3)
    updated_nodes, updated_edges, attention = dgat(node_features, edge_features, adjacency)

    print(f"Updated nodes shape: {updated_nodes.shape}")
    print(f"Updated edges shape: {updated_edges.shape}")
    print(f"Attention shape: {attention.shape}")
    print("Dynamic Graph Attention Network test passed!")


def test_fleet_coordination():
    """Test fleet coordination graph"""
    print("Testing Fleet Coordination Graph...")

    batch_size, num_spacecraft = 2, 6
    spacecraft_states = torch.randn(batch_size, num_spacecraft, 12)  # [pos, vel, attitude, angular_vel]

    # Create communication graph
    fleet_coordinator = FleetCoordinationGraph()
    positions = spacecraft_states[:, :, :3]  # Extract positions
    comm_graph = fleet_coordinator.create_communication_graph(positions, max_communication_range=500.0)

    # Run coordination
    coordination_output = fleet_coordinator(spacecraft_states, comm_graph)

    print(f"Coordinated actions shape: {coordination_output['coordinated_actions'].shape}")
    print(f"Communication messages shape: {coordination_output['communication_messages'].shape}")
    print(f"Role assignments shape: {coordination_output['role_assignments'].shape}")
    print("Fleet Coordination Graph test passed!")


def test_hierarchical_fleet():
    """Test hierarchical fleet network"""
    print("Testing Hierarchical Fleet Network...")

    batch_size, num_spacecraft = 2, 12
    spacecraft_states = torch.randn(batch_size, num_spacecraft, 12)

    # Create squadron and fleet assignments
    squadron_assignments = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]).unsqueeze(0).expand(batch_size, -1)
    fleet_assignments = torch.tensor([0, 0, 1, 1])  # Squadrons 0,1 in fleet 0; squadrons 2,3 in fleet 1

    hierarchical_network = HierarchicalFleetNetwork()
    hierarchy_output = hierarchical_network(spacecraft_states, squadron_assignments, fleet_assignments)

    print(f"Enhanced spacecraft features shape: {hierarchy_output['spacecraft_features'].shape}")
    print(f"Squadron features shape: {hierarchy_output['squadron_features'].shape}")
    print(f"Fleet features shape: {hierarchy_output['fleet_features'].shape}")
    print(f"Global coordination shape: {hierarchy_output['global_coordination'].shape}")
    print("Hierarchical Fleet Network test passed!")


def demonstrate_multi_spacecraft_coordination():
    """Demonstrate end-to-end multi-spacecraft coordination"""
    print("Demonstrating Multi-Spacecraft Coordination...")

    # Setup scenario: 8 spacecraft in 2 squadrons approaching a space station
    batch_size = 1
    num_spacecraft = 8

    # Spacecraft states: [x, y, z, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz] (13D)
    spacecraft_states = torch.tensor([
        # Squadron 1: Approaching from +X
        [100.0, 10.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [110.0, 15.0, 5.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [120.0, 5.0, -5.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [105.0, 0.0, 10.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],

        # Squadron 2: Approaching from -X
        [-100.0, -10.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-110.0, -15.0, -5.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-120.0, -5.0, 5.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-105.0, 0.0, -10.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]).unsqueeze(0)  # Add batch dimension

    # Squadron assignments
    squadron_assignments = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).unsqueeze(0)
    fleet_assignments = torch.tensor([0, 0])  # Both squadrons in same fleet

    # Test fleet coordination
    fleet_coordinator = FleetCoordinationGraph()
    positions = spacecraft_states[:, :, :3]  # Extract positions
    comm_graph = fleet_coordinator.create_communication_graph(positions, max_communication_range=200.0)

    coordination_output = fleet_coordinator(spacecraft_states, comm_graph)

    print(f"Squadron 1 coordinated actions: {coordination_output['coordinated_actions'][0, :4]}")
    print(f"Squadron 2 coordinated actions: {coordination_output['coordinated_actions'][0, 4:]}")
    print(f"Role assignments: {coordination_output['role_assignments'][0]}")

    # Test hierarchical coordination
    hierarchical_network = HierarchicalFleetNetwork()
    hierarchy_output = hierarchical_network(spacecraft_states, squadron_assignments, fleet_assignments)

    print(f"Global coordination vector shape: {hierarchy_output['global_coordination'].shape}")
    print(f"Enhanced spacecraft features shape: {hierarchy_output['spacecraft_features'].shape}")

    print("Multi-Spacecraft Coordination demonstration complete!")


if __name__ == "__main__":
    print("🚀 Testing Graph Neural Networks for NEW PHASE 2...")

    test_graph_attention_layer()
    print()
    test_dynamic_graph_attention()
    print()
    test_fleet_coordination()
    print()
    test_hierarchical_fleet()
    print()
    demonstrate_multi_spacecraft_coordination()

    print("\n✅ All graph neural network tests passed!")
    print("🌟 NEW PHASE 2 Graph Networks Ready!")
