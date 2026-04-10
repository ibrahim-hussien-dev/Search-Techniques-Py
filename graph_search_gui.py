import tkinter as tk
from tkinter import ttk, messagebox
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation
from collections import deque
import heapq

class GraphSearchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Graph Search Visualization")
        self.root.geometry("1100x750")
        self.root.configure(bg="#2c3e50")
        
        # Initialize graph and search algorithms
        self.G = nx.DiGraph()
        self.edge_costs = {}
        self.heuristics = {}
        self.animation_running = False
        self.ani = None
        
        # Set up style and GUI components
        self.setup_style()
        self.create_widgets()
        self.draw_graph()
    
    def setup_style(self):
        """Configure the visual style of the application"""
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure("TFrame", background="#2c3e50")
        self.style.configure("TLabel", background="#2c3e50", foreground="#ecf0f1", font=("Arial", 12))
        self.style.configure("TButton", background="#3498db", foreground="#ecf0f1", font=("Arial", 12))
        self.style.map("TButton", background=[("active", "#2980b9")])
        self.style.configure("TRadiobutton", background="#2c3e50", foreground="#ecf0f1", font=("Arial", 12))
        self.style.configure("TEntry", background="#34495e", foreground="#ecf0f1", fieldbackground="#34495e", insertcolor="#ecf0f1")
        
        # Algorithm button styles
        self.style.configure("BFS.TButton", background="#3498db", foreground="#ffffff", font=("Arial", 10, "bold"))
        self.style.configure("DFS.TButton", background="#e74c3c", foreground="#ffffff", font=("Arial", 10, "bold"))
        self.style.configure("UCS.TButton", background="#9b59b6", foreground="#ffffff", font=("Arial", 10, "bold"))
        self.style.configure("Greedy.TButton", background="#f39c12", foreground="#ffffff", font=("Arial", 10, "bold"))
        self.style.configure("AStar.TButton", background="#2ecc71", foreground="#ffffff", font=("Arial", 10, "bold"))
    
    def create_widgets(self):
        """Create and arrange all GUI components"""
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left frame for graph visualization
        self.left_frame = ttk.Frame(self.main_frame)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.graph_frame = ttk.Frame(self.left_frame)
        self.graph_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Right frame for controls
        self.right_frame = ttk.Frame(self.main_frame)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)
        
        # Graph visualization setup
        self.fig, self.ax = plt.subplots(figsize=(6, 5), facecolor="#2c3e50")
        self.ax.set_facecolor("#2c3e50")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Graph controls
        self.create_graph_controls()
        self.create_search_controls()
        self.create_results_display()
    
    def create_graph_controls(self):
        """Create controls for graph manipulation"""
        ttk.Label(self.right_frame, text="Graph Controls", font=("Arial", 14, "bold")).pack(pady=10)
        
        # Node controls
        node_frame = ttk.Frame(self.right_frame)
        node_frame.pack(fill=tk.X, pady=5)
        ttk.Label(node_frame, text="Node:").pack(side=tk.LEFT)
        self.node_entry = ttk.Entry(node_frame, width=10)
        self.node_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(node_frame, text="Add Node", command=self.add_node).pack(side=tk.LEFT, padx=5)
        
        # Edge controls
        edge_frame = ttk.Frame(self.right_frame)
        edge_frame.pack(fill=tk.X, pady=5)
        ttk.Label(edge_frame, text="From:").pack(side=tk.LEFT)
        self.from_entry = ttk.Entry(edge_frame, width=5)
        self.from_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(edge_frame, text="To:").pack(side=tk.LEFT)
        self.to_entry = ttk.Entry(edge_frame, width=5)
        self.to_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(edge_frame, text="Cost:").pack(side=tk.LEFT)
        self.cost_entry = ttk.Entry(edge_frame, width=5)
        self.cost_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(edge_frame, text="Add Edge", command=self.add_edge).pack(side=tk.LEFT, padx=5)
        
        # Heuristic controls
        heuristic_frame = ttk.Frame(self.right_frame)
        heuristic_frame.pack(fill=tk.X, pady=5)
        ttk.Label(heuristic_frame, text="Node:").pack(side=tk.LEFT)
        self.heuristic_node_entry = ttk.Entry(heuristic_frame, width=5)
        self.heuristic_node_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(heuristic_frame, text="H Value:").pack(side=tk.LEFT)
        self.heuristic_value_entry = ttk.Entry(heuristic_frame, width=5)
        self.heuristic_value_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(heuristic_frame, text="Set Heuristic", command=self.set_heuristic).pack(side=tk.LEFT, padx=5)
        
        # Layout selection
        layout_frame = ttk.Frame(self.right_frame)
        layout_frame.pack(fill=tk.X, pady=5)
        ttk.Label(layout_frame, text="Layout:").pack(side=tk.LEFT)
        self.layout_var = tk.StringVar(value="tree")
        ttk.Radiobutton(layout_frame, text="Tree", variable=self.layout_var, value="tree").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(layout_frame, text="Network", variable=self.layout_var, value="network").pack(side=tk.LEFT, padx=5)
        ttk.Button(layout_frame, text="Apply", command=self.draw_graph).pack(side=tk.LEFT, padx=5)
    
    def create_search_controls(self):
        """Create controls for search operations"""
        search_frame = ttk.Frame(self.right_frame)
        search_frame.pack(fill=tk.X, pady=10)
        ttk.Label(search_frame, text="Initial State:").pack(side=tk.LEFT)
        self.initial_entry = ttk.Entry(search_frame, width=5)
        self.initial_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(search_frame, text="Goal State:").pack(side=tk.LEFT)
        self.goal_entry = ttk.Entry(search_frame, width=5)
        self.goal_entry.pack(side=tk.LEFT, padx=5)
        
        # Algorithm selection
        ttk.Label(self.right_frame, text="Select Search Algorithm:", font=("Arial", 12, "bold")).pack(anchor=tk.W, pady=(10, 5))
        
        alg_frame = ttk.Frame(self.right_frame)
        alg_frame.pack(fill=tk.X, pady=5)
        
        self.search_type = tk.StringVar(value="bfs")
        
        # Algorithm buttons
        self.bfs_btn = ttk.Button(alg_frame, text="BFS", style="BFS.TButton", 
                                 command=lambda: self.select_algorithm("bfs"))
        self.bfs_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.dfs_btn = ttk.Button(alg_frame, text="DFS", style="DFS.TButton", 
                                 command=lambda: self.select_algorithm("dfs"))
        self.dfs_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.ucs_btn = ttk.Button(alg_frame, text="UCS", style="UCS.TButton", 
                                 command=lambda: self.select_algorithm("ucs"))
        self.ucs_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.greedy_btn = ttk.Button(alg_frame, text="Greedy", style="Greedy.TButton", 
                                    command=lambda: self.select_algorithm("greedy"))
        self.greedy_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.astar_btn = ttk.Button(alg_frame, text="A*", style="AStar.TButton", 
                                   command=lambda: self.select_algorithm("astar"))
        self.astar_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        # Initialize the BFS button as selected
        self.bfs_btn.state(["pressed"])
        
        # Action buttons
        ttk.Button(self.right_frame, text="Start Search", command=self.start_search).pack(pady=10)
        ttk.Button(self.right_frame, text="Clear Graph", command=self.clear_graph).pack(pady=5)
        ttk.Button(self.right_frame, text="Load Example Graph", command=self.load_example).pack(pady=5)
    
    def create_results_display(self):
        """Create the results display area"""
        ttk.Label(self.right_frame, text="Results", font=("Arial", 14, "bold")).pack(pady=10)
        
        results_frame = ttk.Frame(self.right_frame)
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(results_frame, text="Visited Nodes:").pack(anchor=tk.W)
        self.visited_text = tk.Text(results_frame, height=3, width=30, bg="#34495e", fg="#ecf0f1", font=("Arial", 11))
        self.visited_text.pack(fill=tk.X, pady=5)
        
        ttk.Label(results_frame, text="Path Found:").pack(anchor=tk.W)
        self.path_text = tk.Text(results_frame, height=3, width=30, bg="#34495e", fg="#ecf0f1", font=("Arial", 11))
        self.path_text.pack(fill=tk.X, pady=5)
        
        ttk.Label(results_frame, text="Path Cost:").pack(anchor=tk.W)
        self.cost_text = tk.Text(results_frame, height=4, width=30, bg="#34495e", fg="#ecf0f1", font=("Arial", 11))
        self.cost_text.pack(fill=tk.X, pady=5)
    
    def select_algorithm(self, algo):
        """Handle algorithm selection"""
        self.search_type.set(algo)
        for btn in [self.bfs_btn, self.dfs_btn, self.ucs_btn, self.greedy_btn, self.astar_btn]:
            btn.state(["!pressed"])
        if algo == "bfs":
            self.bfs_btn.state(["pressed"])
        elif algo == "dfs":
            self.dfs_btn.state(["pressed"])
        elif algo == "ucs":
            self.ucs_btn.state(["pressed"])
        elif algo == "greedy":
            self.greedy_btn.state(["pressed"])
        elif algo == "astar":
            self.astar_btn.state(["pressed"])
    
    def add_node(self):
        """Add a node to the graph"""
        node = self.node_entry.get().strip()
        if node:
            if node not in self.G.nodes():
                self.G.add_node(node)
                self.draw_graph()
                self.node_entry.delete(0, tk.END)
            else:
                messagebox.showinfo("Info", f"Node {node} already exists!")
        else:
            messagebox.showwarning("Warning", "Please enter a node name!")
    
    def add_edge(self):
        """Add an edge to the graph with cost"""
        from_node = self.from_entry.get().strip()
        to_node = self.to_entry.get().strip()
        cost = self.cost_entry.get().strip()
        
        if not from_node or not to_node:
            messagebox.showwarning("Warning", "Please enter both from and to nodes!")
            return
            
        try:
            cost = float(cost) if cost else 1.0
        except ValueError:
            messagebox.showwarning("Warning", "Cost must be a number!")
            return
        
        if from_node not in self.G.nodes():
            self.G.add_node(from_node)
        
        if to_node not in self.G.nodes():
            self.G.add_node(to_node)
        
        self.G.add_edge(from_node, to_node)
        self.edge_costs[(from_node, to_node)] = cost
        self.draw_graph()
        
        self.from_entry.delete(0, tk.END)
        self.to_entry.delete(0, tk.END)
        self.cost_entry.delete(0, tk.END)
    
    def set_heuristic(self):
        """Set heuristic value for a node"""
        node = self.heuristic_node_entry.get().strip()
        value = self.heuristic_value_entry.get().strip()
        
        if not node or not value:
            messagebox.showwarning("Warning", "Please enter both node and heuristic value!")
            return
            
        try:
            value = float(value)
        except ValueError:
            messagebox.showwarning("Warning", "Heuristic value must be a number!")
            return
            
        if node not in self.G.nodes():
            messagebox.showwarning("Warning", f"Node {node} doesn't exist in the graph!")
            return
            
        self.heuristics[node] = value
        self.heuristic_node_entry.delete(0, tk.END)
        self.heuristic_value_entry.delete(0, tk.END)
        messagebox.showinfo("Success", f"Heuristic for node {node} set to {value}")
        self.draw_graph()
    
    def clear_graph(self):
        """Clear the entire graph"""
        self.G.clear()
        self.edge_costs.clear()
        self.heuristics.clear()
        self.draw_graph()
        self.visited_text.delete(1.0, tk.END)
        self.path_text.delete(1.0, tk.END)
        self.cost_text.delete(1.0, tk.END)
    
    def load_example(self):
        """Load an example graph with predefined nodes, edges, and heuristics"""
        self.clear_graph()
        
        # Add nodes
        nodes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        for node in nodes:
            self.G.add_node(node)
        
        # Add edges with costs
        edges = [
            ('A', 'B', 1), ('A', 'C', 2), ('B', 'D', 3), ('B', 'E', 2),
            ('C', 'F', 1), ('C', 'G', 4), ('E', 'H', 5), ('G', 'H', 1)
        ]
        for from_node, to_node, cost in edges:
            self.G.add_edge(from_node, to_node)
            self.edge_costs[(from_node, to_node)] = cost
        
        # Set heuristic values
        heuristics = {
            'A': 6, 'B': 5, 'C': 4, 'D': 4,
            'E': 3, 'F': 3, 'G': 2, 'H': 0
        }
        self.heuristics = heuristics
        
        self.draw_graph()
        self.initial_entry.delete(0, tk.END)
        self.initial_entry.insert(0, 'A')
        self.goal_entry.delete(0, tk.END)
        self.goal_entry.insert(0, 'H')
        
        self.cost_text.delete(1.0, tk.END)
        self.cost_text.insert(tk.END, "Example costs loaded. Click 'Start Search' to see path costs.")
    
    def generate_tree_layout(self):
        """Generate a hierarchical tree layout"""
        if not self.G.nodes():
            return {}
            
        # Try to determine the root node
        root = None
        candidates = [n for n in self.G.nodes() if self.G.in_degree(n) == 0]
        
        if candidates:
            root = max(candidates, key=lambda n: self.G.out_degree(n))
        else:
            root = min(self.G.nodes(), key=lambda n: self.G.in_degree(n))
        
        # Set initial positions mapping
        pos = {}
        levels = {}
        
        # BFS to calculate levels and horizontal positions
        queue = deque([(root, 0)])
        visited = set()
        level_counts = {}
        
        while queue:
            node, level = queue.popleft()
            
            if node in visited:
                continue
                
            visited.add(node)
            
            # Assign to level
            if level not in levels:
                levels[level] = []
                level_counts[level] = 0
                
            levels[level].append(node)
            level_counts[level] += 1
            
            # Add successors to queue
            for successor in self.G.successors(node):
                if successor not in visited:
                    queue.append((successor, level + 1))
            
        # Calculate node positions
        max_level = max(levels.keys()) if levels else 0
        pos = {}
        
        for level, nodes in levels.items():
            y = 1.0 - (level / max(1, max_level))
            
            num_nodes = len(nodes)
            for i, node in enumerate(nodes):
                if num_nodes == 1:
                    x = 0.5
                else:
                    x = i / (num_nodes - 1) if num_nodes > 1 else 0.5
                pos[node] = (x, y)
        
        return pos
    
    def draw_graph(self):
        """Draw the graph with the selected layout"""
        self.ax.clear()
        
        if not self.G.nodes():
            self.ax.set_facecolor("#2c3e50")
            self.ax.set_title("Directed Graph", color="white", fontsize=16)
            self.ax.axis('off')
            self.canvas.draw()
            return
        
        layout_type = self.layout_var.get()
        
        if layout_type == "tree":
            layout = self.generate_tree_layout()
        else:
            layout = nx.spring_layout(self.G, seed=42)
        
        # Draw nodes
        node_colors = ['#3498db' for _ in self.G.nodes()]
        nx.draw_networkx_nodes(self.G, layout, ax=self.ax, node_size=700, 
                              node_color=node_colors, edgecolors='black')
        
        # Draw edges with black cost labels
        edge_labels = {}
        for u, v in self.G.edges():
            if (u, v) in self.edge_costs:
                edge_labels[(u, v)] = self.edge_costs[(u, v)]
        
        nx.draw_networkx_edges(self.G, layout, ax=self.ax, arrowsize=20, 
                              edge_color='#3498db', width=2, arrowstyle='->')
        
        # Draw edge labels with black color and smaller font
        nx.draw_networkx_edge_labels(self.G, layout, ax=self.ax, edge_labels=edge_labels, 
                                    font_color='black', font_size=8)
        
        # Draw node labels with heuristics
        labels = {}
        for node in self.G.nodes():
            labels[node] = node
            if node in self.heuristics:
                labels[node] += f"\nH={self.heuristics[node]}"
        
        nx.draw_networkx_labels(self.G, layout, ax=self.ax, labels=labels, font_size=12, 
                               font_weight='bold', font_color='white')
        
        self.ax.set_facecolor("#2c3e50")
        self.ax.set_title("Directed Graph", color="white", fontsize=16)
        self.ax.axis('off')
        
        self.canvas.draw()
    
    def start_search(self):
        """Start the selected search algorithm"""
        initial = self.initial_entry.get().strip()
        goal = self.goal_entry.get().strip()
        
        if not initial or not goal:
            messagebox.showwarning("Warning", "Please enter both initial and goal states!")
            return
        
        if initial not in self.G.nodes():
            messagebox.showwarning("Warning", f"Initial state '{initial}' is not in the graph!")
            return
        
        if goal not in self.G.nodes():
            messagebox.showwarning("Warning", f"Goal state '{goal}' is not in the graph!")
            return
        
        search_type = self.search_type.get()
        if search_type in ["greedy", "astar"]:
            missing_heuristics = [node for node in self.G.nodes() if node not in self.heuristics]
            if missing_heuristics:
                messagebox.showwarning("Warning", 
                    f"Missing heuristic values for nodes: {', '.join(missing_heuristics)}\n"
                    "Please set heuristic values for all nodes.")
                return
        
        if self.animation_running and self.ani is not None:
            self.ani.event_source.stop()
        
        self.visited_text.delete(1.0, tk.END)
        self.path_text.delete(1.0, tk.END)
        self.cost_text.delete(1.0, tk.END)
        
        layout_type = self.layout_var.get()
        if layout_type == "tree":
            layout = self.generate_tree_layout()
        else:
            layout = nx.spring_layout(self.G, seed=42)
        
        algorithm_name = ""
        path = []
        visited = []
        total_cost = 0
        cost_explanation = ""
        
        if search_type == "bfs":
            path, visited = self.bfs(initial, goal)
            algorithm_name = "Breadth-First Search (BFS)"
            cost_explanation = "BFS doesn't consider edge costs"
        elif search_type == "dfs":
            path, visited = self.dfs(initial, goal)
            algorithm_name = "Depth-First Search (DFS)"
            cost_explanation = "DFS doesn't consider edge costs"
        elif search_type == "ucs":
            path, visited, total_cost = self.ucs(initial, goal)
            algorithm_name = "Uniform Cost Search (UCS)"
            cost_explanation = self.get_ucs_cost_explanation(path)
        elif search_type == "greedy":
            path, visited = self.greedy_search(initial, goal)
            algorithm_name = "Greedy Best-First Search"
            cost_explanation = "Greedy uses only heuristic values"
        elif search_type == "astar":
            path, visited, total_cost = self.a_star_search(initial, goal)
            algorithm_name = "A* Search"
            cost_explanation = self.get_astar_cost_explanation(path)
        
        self.ax.set_title(f"Running {algorithm_name}", color="white", fontsize=16)
        self.canvas.draw()
        
        self.visited_text.insert(tk.END, ' → '.join(visited))
        
        if path:
            self.path_text.insert(tk.END, ' → '.join(path))
        else:
            self.path_text.insert(tk.END, "No path found!")
        
        if path and search_type in ["ucs", "astar"]:
            self.cost_text.insert(tk.END, f"Total cost: {total_cost:.2f}\n{cost_explanation}")
        else:
            self.cost_text.insert(tk.END, cost_explanation)
        
        cost_display = f"{total_cost:.2f}" if path and search_type in ["ucs", "astar"] else "N/A"
        messagebox.showinfo("Search Complete", 
                         f"Algorithm: {algorithm_name}\n"
                         f"Initial State: {initial}\n"
                         f"Goal State: {goal}\n"
                         f"Path Found: {' → '.join(path) if path else 'No path found!'}\n"
                         f"Total Cost: {cost_display}\n"
                         f"Nodes Visited: {len(visited)}")
        
        self.animate_search(layout, visited, path, algorithm_name)
    
    def get_ucs_cost_explanation(self, path):
        """Generate explanation of UCS cost calculation"""
        if not path:
            return "No path found - no cost calculated"
            
        explanation = "Cost calculation:\n"
        total = 0
        for i in range(len(path)-1):
            from_node = path[i]
            to_node = path[i+1]
            cost = self.edge_costs.get((from_node, to_node), 1.0)
            explanation += f"{from_node}→{to_node}: {cost:.1f}\n"
            total += cost
        explanation += f"Total: {total:.1f}"
        return explanation

    def get_astar_cost_explanation(self, path):
        """Generate explanation of A* cost calculation"""
        if not path:
            return "No path found - no cost calculated"
            
        explanation = "A* cost (g + h):\n"
        total_g = 0
        for i in range(len(path)-1):
            from_node = path[i]
            to_node = path[i+1]
            g_cost = self.edge_costs.get((from_node, to_node), 1.0)
            h_cost = self.heuristics.get(to_node, 0)
            total_g += g_cost
            explanation += f"{from_node}→{to_node}: {g_cost:.1f} (g) + {h_cost:.1f} (h) = {g_cost+h_cost:.1f}\n"
        explanation += f"Total path cost (g only): {total_g:.1f}"
        return explanation
    
    def bfs(self, initial, goal):
        """Breadth-First Search implementation"""
        visited = []
        queue = deque([(initial, [initial])])
        
        while queue:
            node, path = queue.popleft()
            
            if node not in visited:
                visited.append(node)
                
                if node == goal:
                    return path, visited
                
                for neighbor in self.G.successors(node):
                    if neighbor not in visited:
                        new_path = path + [neighbor]
                        queue.append((neighbor, new_path))
        
        return [], visited
    
    def dfs(self, initial, goal):
        """Depth-First Search implementation"""
        visited = []
        stack = [(initial, [initial])]
        
        while stack:
            node, path = stack.pop()
            
            if node not in visited:
                visited.append(node)
                
                if node == goal:
                    return path, visited
                
                neighbors = list(self.G.successors(node))
                for neighbor in reversed(neighbors):
                    if neighbor not in visited:
                        new_path = path + [neighbor]
                        stack.append((neighbor, new_path))
        
        return [], visited
    
    def ucs(self, initial, goal):
        """Uniform Cost Search implementation"""
        visited = []
        queue = [(0, initial, [initial])]
        heapq.heapify(queue)
        
        while queue:
            total_cost, node, path = heapq.heappop(queue)
            
            if node not in visited:
                visited.append(node)
                
                if node == goal:
                    return path, visited, total_cost
                
                for neighbor in self.G.successors(node):
                    if neighbor not in visited:
                        edge_cost = self.edge_costs.get((node, neighbor), 1.0)
                        new_cost = total_cost + edge_cost
                        new_path = path + [neighbor]
                        heapq.heappush(queue, (new_cost, neighbor, new_path))
        
        return [], visited, 0
    
    def greedy_search(self, initial, goal):
        """Greedy Best-First Search implementation"""
        visited = []
        queue = [(self.heuristics.get(initial, 0), initial, [initial])]
        heapq.heapify(queue)
        
        while queue:
            _, node, path = heapq.heappop(queue)
            
            if node not in visited:
                visited.append(node)
                
                if node == goal:
                    return path, visited
                
                for neighbor in self.G.successors(node):
                    if neighbor not in visited:
                        heuristic = self.heuristics.get(neighbor, 0)
                        new_path = path + [neighbor]
                        heapq.heappush(queue, (heuristic, neighbor, new_path))
        
        return [], visited
    
    def a_star_search(self, initial, goal):
        """A* Search implementation"""
        visited = []
        queue = [(0 + self.heuristics.get(initial, 0), initial, [initial], 0)]
        heapq.heapify(queue)
        
        while queue:
            f_cost, node, path, g_cost = heapq.heappop(queue)
            
            if node not in visited:
                visited.append(node)
                
                if node == goal:
                    return path, visited, g_cost
                
                for neighbor in self.G.successors(node):
                    if neighbor not in visited:
                        edge_cost = self.edge_costs.get((node, neighbor), 1.0)
                        new_g_cost = g_cost + edge_cost
                        new_f_cost = new_g_cost + self.heuristics.get(neighbor, 0)
                        new_path = path + [neighbor]
                        heapq.heappush(queue, (new_f_cost, neighbor, new_path, new_g_cost))
        
        return [], visited, 0
    
    def animate_search(self, layout, visited, path, algorithm_name):
        """Animate the search process"""
        if self.animation_running and self.ani is not None:
            self.ani.event_source.stop()
        
        all_nodes = list(self.G.nodes())
        visited_so_far = []
        
        def update(frame):
            self.ax.clear()
            
            edge_colors = []
            edge_widths = []
            for u, v in self.G.edges():
                if path and len(visited_so_far) >= len(visited):
                    is_path_edge = False
                    for i in range(len(path)-1):
                        if u == path[i] and v == path[i+1]:
                            is_path_edge = True
                            break
                    
                    if is_path_edge:
                        edge_colors.append('#2ecc71')
                        edge_widths.append(3)
                    else:
                        edge_colors.append('#95a5a6')
                        edge_widths.append(1.5)
                else:
                    edge_colors.append('#3498db')
                    edge_widths.append(2)
            
            nx.draw_networkx_edges(self.G, layout, ax=self.ax, arrowsize=20, 
                               edge_color=edge_colors, width=edge_widths, arrowstyle='->')
            
            edge_labels = {}
            for u, v in self.G.edges():
                if (u, v) in self.edge_costs:
                    edge_labels[(u, v)] = self.edge_costs[(u, v)]
            
            # Draw edge labels with black color and smaller font
            nx.draw_networkx_edge_labels(self.G, layout, ax=self.ax, edge_labels=edge_labels, 
                                      font_color='black', font_size=8)
            
            node_colors = []
            node_sizes = []
            for node in all_nodes:
                if node in path and len(visited_so_far) >= len(visited):
                    node_colors.append('#2ecc71')
                    node_sizes.append(800)
                elif node in visited_so_far:
                    node_colors.append('#e74c3c')
                    node_sizes.append(700)
                else:
                    node_colors.append('#3498db')
                    node_sizes.append(600)
            
            nx.draw_networkx_nodes(self.G, layout, ax=self.ax, node_size=node_sizes, 
                               node_color=node_colors, edgecolors='black')
            
            labels = {}
            for node in all_nodes:
                labels[node] = node
                if node in self.heuristics:
                    labels[node] += f"\nH={self.heuristics[node]}"
            
            nx.draw_networkx_labels(self.G, layout, ax=self.ax, labels=labels, font_size=12, 
                                  font_weight='bold', font_color='white')
            
            if frame < len(visited):
                visited_so_far.append(visited[frame])
            
            self.ax.set_facecolor("#2c3e50")
            
            if frame < len(visited):
                current_step = f"Step {frame+1}: Visiting {visited[frame]}"
                self.ax.set_title(f"{algorithm_name}\n{current_step}", color="white", fontsize=14)
            elif path:
                self.ax.set_title(f"{algorithm_name}\nPath found: {' → '.join(path)}", color="white", fontsize=14)
            else:
                self.ax.set_title(f"{algorithm_name}\nNo path found!", color="white", fontsize=14)
            self.ax.axis('off')
        
            self.canvas.draw()
        
        self.animation_running = True
        self.ani = animation.FuncAnimation(
            self.fig, update, frames=len(visited)+1, interval=600, repeat=True, repeat_delay=2000
        )
        self.canvas.draw()