"""Competency Directed Acyclic Graph (DAG) for Skill Progression.

Models technical prerequisite relationships, skill clusters, and milestone paths
to assess non-linear candidate growth and competency acquisition velocity.
"""

from typing import Dict, List, Optional, Set, Tuple, Any
import networkx as nx

from src.matching.esco_taxonomies import ESCO_SKILL_TAXONOMY, TaxonomySkill


class CompetencyDAG:
    """Directed Acyclic Graph representing professional skill hierarchies and dependencies."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self._build_graph()

    def _build_graph(self):
        """Constructs the DAG from ESCO/O*NET skill taxonomies."""
        for skill_name, skill in ESCO_SKILL_TAXONOMY.items():
            self.graph.add_node(
                skill_name,
                name=skill.name,
                cluster=skill.cluster,
                complexity=skill.complexity_level
            )

        # Add prerequisite dependency edges: prerequisite -> skill
        for skill_name, skill in ESCO_SKILL_TAXONOMY.items():
            for prereq in skill.prerequisites:
                if prereq in ESCO_SKILL_TAXONOMY:
                    self.graph.add_edge(prereq, skill_name)

    def get_prerequisite_depth(self, skill_name: str) -> int:
        """Calculates topological prerequisite depth of a given skill."""
        skill_key = skill_name.lower()
        if skill_key not in self.graph:
            return 1
        ancestors = nx.ancestors(self.graph, skill_key)
        return len(ancestors) + 1

    def evaluate_skill_progression(self, candidate_skills: List[str]) -> Dict[str, Any]:
        """Evaluates graph-based progression, cluster diversity, and milestone completions."""
        cand_keys = {s.lower() for s in candidate_skills if s.lower() in self.graph}
        if not cand_keys:
            return {
                "clusters_covered": [],
                "advanced_milestones": 0,
                "graph_coverage_ratio": 0.0,
                "mean_complexity": 1.5
            }

        clusters: Dict[str, int] = {}
        complexities: List[float] = []
        milestones = 0

        for k in cand_keys:
            node_data = self.graph.nodes[k]
            cl = node_data.get("cluster", "General")
            clusters[cl] = clusters.get(cl, 0) + 1
            comp = node_data.get("complexity", 1.5)
            complexities.append(comp)
            if comp >= 3.0:
                milestones += 1

        mean_comp = sum(complexities) / len(complexities) if complexities else 1.5
        coverage = len(cand_keys) / max(1, len(self.graph.nodes))

        return {
            "clusters_covered": list(clusters.keys()),
            "cluster_distribution": clusters,
            "advanced_milestones": milestones,
            "graph_coverage_ratio": round(coverage, 4),
            "mean_complexity": round(mean_comp, 2)
        }
