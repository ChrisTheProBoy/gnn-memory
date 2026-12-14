# **Architecture Specification: Reactive GNN Memory for Local Agents**

This document outlines a hybrid, event-driven memory engine designed for local autonomous agents. It bridges the gap between lightweight statistical memory (like TF-IDF) and heavy semantic memory (GraphRAG), specifically optimized for local consumer hardware9

## **1\. The Core Problem**

Modern autonomous agents face a context bottleneck. When an error occurs, an agent must ingest massive amounts of project code and logs to understand the system.

1. **Statistical memory (TF-IDF/Recall):** Fails to understand hidden multi-hop dependencies. It only matches literal text keywords.  
2. **Enterprise memory (GraphRAG):** Uses expensive LLM calls to manually extract entities, stores them in static databases (Neo4j), and requires massive cloud compute budgets, making it inviable for real-time local execution.

**The Solution:** A computational dependency graph built deterministically via code parsers, mapped to a neural network, and activated only during critical interrupts.

## **2\. The 3-Tier Hybrid Architecture**

To prevent a living Graph Neural Network (GNN) from maxing out a 4GB VRAM GPU constantly, the workload is split into three strict phases:

### **Layer 1: The Live Structural Watcher (Zero VRAM)**

A continuous, event-driven background daemon that maps the physical shape of the codebase without using machine learning.

* **Mechanism:** When a file is saved, an Abstract Syntax Tree (AST) parser (e.g., Python's ast module) reads the code.  
* **Action:** It identifies classes, functions, variable dependencies, and cross-file imports, instantly updating a localized in-memory graph (using a library like NetworkX).  
* **Cost:** Near-zero. Runs purely on a single CPU thread.

### **Layer 2: Targeted Inference (Micro-Burst VRAM)**

The neural network (GNN) remains asleep until the agent encounters a roadblock that requires deep multi-hop reasoning.

* **Trigger:** The terminal throws a stack trace, or the routing agent requests architectural context.  
* **Action:** The system isolates the specific subgraph related to the error. It loads this subgraph into the GPU and executes **Neural Message Passing**. Nodes mathematically push their state weights across the edges (e.g., a database connection failure propagates its weight up through the middleware node to the UI node).  
* **Payload Output:** The GNN isolates the highest-weighted pathway and feeds this precise 400-token logical sequence to the LLM.  
* **Cost:** GPU wakes up, runs a 2-second tensor calculation, and instantly flushes VRAM to free up space for the local LLM.

### **Layer 3: Batch Synthesis (Session End VRAM)**

Replaces the need to upload thousands of terminal logs into tomorrow's session.

* **Mechanism:** Triggered by a manual /save or IDE close event.  
* **Action:** The GNN wakes up and evaluates the *entire* session graph. It applies PageRank and graph convolution algorithms to identify the core architectural changes made that day. It snips out abandoned test files and dead ends, compressing the day's work into a dense context.md and serialized graph file.

## **3\. Industry Comparison: Why This Defeats Enterprise GraphRAG**

The industry standard treats graphs as passive libraries. This architecture treats the graph as an active logic circuit.

| Feature | Enterprise GraphRAG (Microsoft, Letta) | Reactive GNN Memory (This Architecture) |
| :---- | :---- | :---- |
| **Construction Engine** | LLMs read files and guess relationships. | AST mathematically parses exact syntax relationships. |
| **Token Cost to Build** | Massive (Thousands of tokens per file). | Zero (Standard library Python parsing). |
| **Storage Medium** | Static Knowledge Graph (Neo4j database). | Dynamic Computational Graph (PyTorch / DGL). |
| **Traversal Method** | Database queries (Cypher / Semantic Vector Search). | Neural Message Passing (Graph Attention Networks). |
| **Core Function** | Summarizing high-level clusters ("Community Detection"). | Slicing precise diagnostic traces for bug fixing. |

> **The Technical Differentiator:** If File A imports File B, GraphRAG just writes a text database entry: \[File A\] \-\> depends on \-\> \[File B\]. Your GNN memory creates a tensor connection. If File B breaks, its internal mathematical weight drops, which physically alters the tensor output of File A during inference without the LLM ever needing to read the text.

## **4\. Hardware Economy & Feasibility**

Running active neural networks locally usually requires H100 server clusters. This architecture is designed explicitly around constrained hardware.

* **Bypassing Database Overhead:** By using NetworkX in RAM instead of a Neo4j server, you eliminate continuous memory bloat.  
* **Protecting Context Windows:** By feeding the LLM only the top-weighted subgraphs from Layer 2, you stretch free-tier OpenRouter limits and allow smaller, faster models (like Llama 3 8B or OmniRoute fallbacks) to perform on par with Claude 3.5 Sonnet, because the prompt contains zero noise.  
* **Thermal Protection:** Because the GNN only runs during terminal errors and session ends (Layers 2 & 3), your laptop CPU/GPU is permitted to idle, protecting battery life and preventing thermal throttling during normal typing.

