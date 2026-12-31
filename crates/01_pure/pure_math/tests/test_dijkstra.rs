//! Integration tests for test dijkstra.
#[cfg(test)]
mod tests {
    use pure_math::pure_math::graph_theory::{
        GraphTheoryError,
        dijkstra::{bellman_ford, dijkstra, try_dijkstra},
        graph::{DiGraph, UnGraph},
    };

    #[test]
    #[verified_engine::verified]
    fn test_dijkstra_directed_simple() {
        // Create a simple directed graph
        // (0) --10--> (1)
        // | \          ^
        // |  5         |
        // v   \        |
        // (2) --2--> (3) --1--> (1)
        //            |
        //            4
        //            v
        //            (4)

        let mut graph = DiGraph::<(), i32>::new();
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());
        let n3 = graph.add_node(());
        let n4 = graph.add_node(());

        graph.add_edge(n0, n1, 10);
        graph.add_edge(n0, n2, 5);
        graph.add_edge(n2, n3, 2);
        graph.add_edge(n3, n1, 1);
        graph.add_edge(n3, n4, 4);

        // Path 0->1: cost 10
        // Path 0->2->3->1: cost 5+2+1 = 8 (Shorter)
        // Path 0->2->3->4: cost 5+2+4 = 11

        let result = dijkstra(&graph, n0);

        assert_eq!(*result.distances.get(&n0).unwrap(), 0);
        assert_eq!(*result.distances.get(&n1).unwrap(), 8);
        assert_eq!(*result.distances.get(&n2).unwrap(), 5);
        assert_eq!(*result.distances.get(&n3).unwrap(), 7);
        assert_eq!(*result.distances.get(&n4).unwrap(), 11);

        // Check predecessor for n1, should be n3
        assert_eq!(*result.predecessors.get(&n1).unwrap(), n3);
        // Predecessor for n3 should be n2
        assert_eq!(*result.predecessors.get(&n3).unwrap(), n2);
        // Predecessor for n2 should be n0
        assert_eq!(*result.predecessors.get(&n2).unwrap(), n0);
    }

    #[test]
    #[verified_engine::verified]
    fn test_dijkstra_undirected() {
        // Simple undirected graph
        // (0) --1-- (1) --2-- (2)
        //  |         |
        //  4         3
        //  |         |
        // (3) --1-- (4)

        let mut graph = UnGraph::<(), i32>::new_undirected();
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());
        let n3 = graph.add_node(());
        let n4 = graph.add_node(());

        graph.add_edge(n0, n1, 1);
        graph.add_edge(n1, n2, 2);
        graph.add_edge(n0, n3, 4);
        graph.add_edge(n1, n4, 3);
        graph.add_edge(n3, n4, 1);

        // Shortest path to n4:
        // 0->1->4 = 1+3 = 4
        // 0->3->4 = 4+1 = 5
        // So dist(0, 4) = 4.

        // Shortest path to n3:
        // 0->3 = 4
        // 0->1->4->3 = 1+3+1 = 5
        // So dist(0, 3) = 4. Wait, 0->1->4 is 4, 4->3 is 1, so 5. 0->3 is 4. Correct.

        let result = dijkstra(&graph, n0);

        assert_eq!(*result.distances.get(&n4).unwrap(), 4);
        assert_eq!(*result.predecessors.get(&n4).unwrap(), n1);
    }

    #[test]
    #[verified_engine::verified]
    fn test_dijkstra_f64_weights() {
        // Graph with float weights
        // (0) -- 0.5 --> (1) -- 0.5 --> (2)
        // |
        // \-- 1.2 --> (2)

        let mut graph = DiGraph::<(), f64>::new();
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());

        graph.add_edge(n0, n1, 0.5);
        graph.add_edge(n1, n2, 0.5);
        graph.add_edge(n0, n2, 1.2);

        // Path 0->1->2 is 1.0
        // Path 0->2 is 1.2

        let result = dijkstra(&graph, n0);

        assert!(
            (result.distances.get(&n2).unwrap() - 1.0).abs()
                < math_commons::registry::TOLERANCE_FAST
        );
        assert_eq!(*result.predecessors.get(&n2).unwrap(), n1);
    }

    #[test]
    #[verified_engine::verified]
    fn test_try_dijkstra_rejects_negative_and_non_finite_weights() {
        let mut dir = DiGraph::<(), f64>::new();
        let a = dir.add_node(());
        let b = dir.add_node(());
        dir.add_edge(a, b, -0.25);
        assert!(matches!(
            try_dijkstra(&dir, a),
            Err(GraphTheoryError::InvalidWeight { .. })
        ));

        let mut nan_g = DiGraph::<(), f64>::new();
        let u = nan_g.add_node(());
        let v = nan_g.add_node(());
        nan_g.add_edge(u, v, f64::NAN);
        assert!(matches!(
            try_dijkstra(&nan_g, u),
            Err(GraphTheoryError::InvalidWeight { .. })
        ));
        let res = dijkstra(&nan_g, u);
        assert_eq!(res.distances.len(), 1);

        let mut undir = UnGraph::<(), f64>::new_undirected();
        let x = undir.add_node(());
        let y = undir.add_node(());
        undir.add_edge(x, y, -1.0);
        assert!(matches!(
            try_dijkstra(&undir, x),
            Err(GraphTheoryError::InvalidWeight { .. })
        ));
    }

    #[test]
    #[verified_engine::verified]
    fn test_dijkstra_settles_once_and_bellman_ford_solves_exponential_negative_dag() {
        let mut dag = DiGraph::<(), f64>::new();
        let mut cur = dag.add_node(());
        let start = cur;
        for level in 0..22_u32 {
            let mid = dag.add_node(());
            let next = dag.add_node(());
            let scale = 2.0_f64.powi((22 - level) as i32);
            dag.add_edge(cur, next, 0.0);
            dag.add_edge(cur, mid, scale);
            dag.add_edge(mid, next, -2.0 * scale);
            cur = next;
        }
        let settled_once = dijkstra(&dag, start);
        assert_eq!(settled_once.distances.len(), dag.node_count());

        let exact = bellman_ford(&dag, start).expect("DAG has no negative cycle");
        let expected = -(((1_i64 << 23) - 2) as f64);
        assert!((exact.distances[&cur] - expected).abs() < 1e-6);
    }

    #[test]
    #[verified_engine::verified]
    fn test_bellman_ford_detects_reachable_negative_cycle_only() {
        let mut g = DiGraph::<(), f64>::new();
        let n0 = g.add_node(());
        let n1 = g.add_node(());
        let n2 = g.add_node(());
        let u0 = g.add_node(());
        let u1 = g.add_node(());
        // Unreachable negative cycle u0 <-> u1 must not poison shortest paths from n0.
        g.add_edge(u0, u1, -2.0);
        g.add_edge(u1, u0, -2.0);
        g.add_edge(n0, n1, 4.0);
        g.add_edge(n1, n2, -2.5);
        g.add_edge(n0, n2, 3.0);

        let res = bellman_ford(&g, n0).expect("unreachable cycle ignored");
        assert!((res.distances[&n2] - 1.5).abs() < 1e-12);
        assert_eq!(res.predecessors[&n2], n1);

        // Connect n2 -> u0 so the negative cycle becomes reachable from n0.
        g.add_edge(n2, u0, 1.0);
        assert!(matches!(
            bellman_ford(&g, n0),
            Err(GraphTheoryError::NegativeCycle)
        ));
    }

    #[test]
    #[verified_engine::verified]
    fn test_bellman_ford_rejects_extreme_negative_cycle_overflow() {
        let mut g = DiGraph::<(), f64>::new();
        let n0 = g.add_node(());
        let n1 = g.add_node(());
        let n2 = g.add_node(());
        g.add_edge(n0, n1, -1e308);
        g.add_edge(n1, n2, -1e308);
        g.add_edge(n2, n0, -1e308);

        assert!(matches!(
            bellman_ford(&g, n0),
            Err(GraphTheoryError::InvalidWeight { .. })
        ));
    }
}
