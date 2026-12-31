# Hat Game — Adversarial Search and Artificial Intelligence

A Python implementation of a two-player strategic board game using adversarial search, heuristic evaluation, and learned evaluation functions.

This project investigates the performance of intelligent game-playing agents by comparing manually designed and learned evaluation functions within a competitive search environment.

## Course Information

| Information | Details |
|---|---|
| Course | Artificial Intelligence |
| Instructor | Dr. Katanforoush |
| Student | Partow Roshani |
| Semester | Fall 2026 |
| Language | Python |

## Table of Contents

- [Introduction](#introduction)
- [Project Objectives](#project-objectives)
- [Game Description](#game-description)
- [Problem Formulation](#problem-formulation)
- [Adversarial Search](#adversarial-search)
- [Evaluation Functions](#evaluation-functions)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Running the Evaluation](#running-the-evaluation)
- [Experimental Evaluation](#experimental-evaluation)
- [Testing and Validation](#testing-and-validation)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [Acknowledgments](#acknowledgments)

## Introduction

The Hat Game is a two-player, turn-based strategic board game involving the placement and manipulation of hats and bricks according to a predefined set of rules.

The project models the game as an adversarial search problem in which two competing agents attempt to achieve their respective winning conditions.

The main focus is the implementation of intelligent agents capable of exploring possible future game states, considering opposing actions, and selecting appropriate moves.

Two different evaluation functions are investigated:

- A manually designed heuristic evaluation function.
- A learned evaluation function.

Their performance is compared through automated competitive matches.

## Project Objectives

- Implement the rules and mechanics of the Hat Game.
- Formulate the game as an adversarial search problem.
- Represent game states, legal actions, and state transitions.
- Implement depth-limited competitive search.
- Develop a heuristic evaluation function.
- Use a learned evaluation function for game-state assessment.
- Compare heuristic and learned agents through automated games.
- Investigate the effect of search depth on decision-making.
- Detect terminal states and determine game outcomes.

## Game Description

The Hat Game consists of two competing players who take turns performing legal actions on a shared board.

Each action modifies the current game configuration and may influence the available actions of both players in subsequent turns.

### Game Elements

- **Board:** Represents the current game configuration.
- **Players:** The two competing participants.
- **Hats:** Game pieces controlled by the players.
- **Bricks:** Structural elements used in hat placement.
- **Occupied hats:** Hats currently placed in an occupied position.
- **Resting hats:** Hats temporarily placed in the resting state.

### Game Mechanics

The game engine manages legal placement, movement, and changes in the status of game elements.

To return a resting hat to an occupied state, a new brick is placed underneath it. The resulting hat-and-brick structure may then be placed in any position that satisfies the game's legal placement constraints.

### Game Outcomes

The game has three possible outcomes:

- **Win:** A player satisfies one of the defined winning conditions.
- **Loss:** The opposing player satisfies a winning condition.
- **Draw:** The game terminates without either player satisfying a winning condition.

## Problem Formulation

The Hat Game is formulated as an adversarial search problem consisting of states, actions, transitions, terminal conditions, and evaluation functions.

| Element | Description |
|---|---|
| Initial State | The starting configuration of the game |
| State Space | Possible game configurations |
| Players | Two competing agents |
| Actions | Legal moves available in a given state |
| Transition Model | Determines the state resulting from an action |
| Terminal Test | Determines whether the game has ended |
| Utility | Represents the outcome of a terminal state |
| Evaluation Function | Estimates the quality of a non-terminal state |

### State Representation

A game state contains the information required to describe the current situation of the game, generate legal actions, and determine whether a winning condition has been satisfied.

This includes:

- Board configuration.
- Hat positions and statuses.
- Brick positions.
- Current player.
- Information required for move validation and terminal-state detection.

### State Transition

A state transition occurs when a legal action is applied to the current game state.

```text
Next State = Transition(Current State, Action)
```

The resulting state becomes the basis for the opposing player's next decision.

## Adversarial Search

Adversarial search is the primary artificial intelligence approach used in this project.

Unlike single-agent search problems, adversarial search must account for the decisions of an opponent whose actions may conflict with the current player's objectives.

The agent explores possible sequences of actions, evaluates their resulting states, and selects a move based on the anticipated behavior of the opponent.

### Game Tree

The game is represented as a search tree in which:

- Each node represents a game state.
- Each edge represents a legal action.
- Consecutive levels represent alternating player turns.
- Terminal nodes represent final game outcomes.
- Non-terminal leaf nodes are assessed using an evaluation function.

```mermaid
flowchart TD
    A["Current State — Player 1"] --> B["Action 1 — Player 2"]
    A --> C["Action 2 — Player 2"]
    B --> D["State 1"]
    B --> E["State 2"]
    C --> F["State 3"]
    C --> G["State 4"]
```

### Depth-Limited Search

Exploring the entire game tree can be computationally expensive due to the large number of possible game states.

Depth-limited search restricts the exploration of the game tree to a specified number of levels.

When the search reaches its depth limit before encountering a terminal state, an evaluation function is used to estimate the quality of the current position.

Increasing the search depth may improve decision-making by allowing the agent to consider more future actions. However, it also increases computational cost.

## Evaluation Functions

Evaluation functions are used to estimate the quality of non-terminal game states during adversarial search.

The project investigates two approaches.

### 1. Heuristic Evaluation Function

The heuristic evaluation function uses manually designed criteria to estimate the quality of a game state.

A general weighted heuristic function can be expressed as:

```text
H(s) = w1 × f1(s) + w2 × f2(s) + ... + wn × fn(s)
```

Where:

- `s` is the current game state.
- `fi(s)` represents a feature extracted from the state.
- `wi` represents the weight associated with that feature.
- `H(s)` is the estimated value of the state.

The heuristic function acts as a baseline for evaluating the performance of the learned approach.

### 2. Learned Evaluation Function

The learned evaluation function uses parameters obtained through a learning process to estimate the quality of game states.

Its objective is to investigate whether a data-driven evaluation method can produce better competitive decisions than a manually designed heuristic function.

Both evaluation functions can be used within the adversarial search process, allowing their performance to be compared under similar experimental conditions.

### Comparison of Evaluation Approaches

| Characteristic | Heuristic Evaluation | Learned Evaluation |
|---|---|---|
| Evaluation criteria | Manually designed | Learned from data |
| Main role | Baseline evaluation | Data-driven evaluation |
| Search environment | Adversarial search | Adversarial search |
| Decision quality depends on | Feature design and weights | Learned parameters and training quality |
| Performance assessment | Competitive matches | Competitive matches |

## System Architecture

The project consists of the following functional components:

| Component | Responsibility |
|---|---|
| Game Engine | Implements game rules and mechanics |
| State Representation | Stores the current game configuration |
| Action Generator | Generates legal actions |
| Transition Model | Applies actions to game states |
| Terminal State Detection | Determines whether the game has ended |
| Adversarial Search | Explores future game states and opposing actions |
| Heuristic Evaluation | Estimates state quality using predefined criteria |
| Learned Evaluation | Estimates state quality using learned parameters |
| Comparison System | Executes matches and compares agent performance |

### Decision-Making Workflow

```mermaid
flowchart TD
    A[Initial Game State] --> B[Generate Legal Actions]
    B --> C[Adversarial Search]
    C --> D{Terminal State?}
    D -->|Yes| E[Calculate Terminal Utility]
    D -->|No| F{Evaluation Function}
    F --> G[Heuristic Evaluation]
    F --> H[Learned Evaluation]
    E --> I[Select Best Action]
    G --> I
    H --> I
    I --> J[Apply Action]
    J --> K{Game Over?}
    K -->|No| B
    K -->|Yes| L[Record Game Outcome]
```

## Installation

### Prerequisites

- Python 3
- Git
- Required Python dependencies

### Clone the Repository

```bash
git clone https://github.com/PartowRoshani/ai-hat-game.git
cd ai-hat-game
python -m pip install -r requirements.txt
python main.py
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies required by the project.

## Running the Evaluation

The `compare_eval.py` script runs automated matches between the heuristic and learned evaluation agents.

```bash
python compare_eval.py --pairs 50 --depth 2
```

### Command-Line Arguments

| Argument | Description | Example |
|---|---|---|
| `--pairs` | Number of match pairs | `50` |
| `--depth` | Adversarial search depth | `2` |

Each pair consists of two games. The learned and heuristic agents exchange player positions between the two games.

This reduces potential bias caused by the order of play.

### Example Output

```text
Pair 1/50 | Learned player: 1 | Winner: draw
Pair 1/50 | Learned player: 2 | Winner: heuristic
Pair 2/50 | Learned player: 1 | Winner: learned
Pair 2/50 | Learned player: 2 | Winner: heuristic
Pair 3/50 | Learned player: 1 | Winner: learned
Pair 3/50 | Learned player: 2 | Winner: heuristic
```

## Experimental Evaluation

The experimental evaluation compares the performance of the two evaluation approaches within the same adversarial search environment.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Match pairs | 50 |
| Total games | 100 |
| Search depth | 2 |
| Number of agents | 2 |
| Evaluation methods | Heuristic and Learned |
| Player assignment | Alternated |

### Performance Metrics

The following metrics can be used to analyze agent performance:

- Total number of wins for each agent.
- Total number of losses for each agent.
- Number of drawn games.
- Win rate.
- Performance as Player 1 and Player 2.
- Effect of different search depths.

The win rate is calculated as:

```text
Win Rate (%) = (Number of Wins / Total Games) × 100
```

The draw rate is calculated as:

```text
Draw Rate (%) = (Number of Draws / Total Games) × 100
```

The paired experimental design allows both agents to compete from different starting positions under equivalent search-depth settings.

## Testing and Validation

The main aspects considered for testing and validation include:

- Game-state initialization.
- Legal action generation.
- Invalid action rejection.
- Correct placement of hats and bricks.
- Reactivation of resting hats.
- State transitions.
- Winning-condition detection.
- Draw handling.
- Evaluation function behavior.
- Adversarial search behavior.
- Player position alternation.
- Automated match execution.

## Limitations

The performance of the agents is affected by several factors:

- Accuracy of the evaluation functions.
- Search depth and branching factor.
- Computational complexity of the game tree.
- Quality and coverage of the learning data.
- Accuracy of the implemented game rules.

Depth-limited search cannot guarantee optimal decisions in every state, particularly when important consequences occur beyond the search horizon.

## Future Improvements

Possible extensions of the project include:

- Optimizing adversarial search and reducing unnecessary state exploration.
- Improving the heuristic evaluation function.
- Expanding the training dataset.
- Investigating alternative learning methods.
- Evaluating agents at different search depths.
- Analyzing execution time and memory consumption.
- Developing a graphical interface for interactive gameplay.
- Visualizing game trees and agent decisions.
- Conducting more extensive experimental comparisons.

## Technologies and AI Concepts

- Python
- Artificial Intelligence
- Adversarial Search
- Game Tree Search
- Depth-Limited Search
- State Space Representation
- Heuristic Evaluation
- Learned Evaluation
- Machine Learning
- Automated Agent Evaluation

## Author

**Partow Roshani**

Artificial Intelligence Course  
Fall 2026

## Acknowledgments

This project was developed as part of the Artificial Intelligence course under the supervision of Dr. Katanforoush during the Fall 2026 semester.
