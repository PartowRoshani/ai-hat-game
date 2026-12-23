# Hat Game — Artificial Intelligence

An artificial intelligence project focused on implementing a two-player strategic board game using greedy decision-making, game tree search, heuristic evaluation, and learned evaluation functions.

## Course Information

| Information | Details |
|---|---|
| Course | Artificial Intelligence |
| Instructor | Dr. Katanforoush |
| Student | Partow Roshani |
| Semester | Fall 2026 |
| Programming Language | Python |

## Table of Contents

- [Introduction](#introduction)
- [Project Objectives](#project-objectives)
- [Game Description](#game-description)
- [Game State Representation](#game-state-representation)
- [Artificial Intelligence Approaches](#artificial-intelligence-approaches)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Running the Evaluation](#running-the-evaluation)
- [Performance Evaluation](#performance-evaluation)
- [Testing and Validation](#testing-and-validation)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [Acknowledgments](#acknowledgments)

## Introduction

The Hat Game is a two-player strategic board game in which players make decisions based on the placement and movement of hats and bricks.

This project investigates how artificial intelligence techniques can be used to select appropriate actions, evaluate game states, and compete against other intelligent agents.

Two evaluation approaches are considered: a manually designed heuristic evaluation function and a learned evaluation function. Their performance is compared through automated matches under the same game rules and search-depth settings.

## Project Objectives

The main objectives of this project are:

- Implement the rules and mechanics of the Hat Game.
- Represent the game as a search problem.
- Generate and validate legal actions for each player.
- Implement greedy decision-making.
- Develop a heuristic evaluation function.
- Use a learned evaluation function for game-state assessment.
- Compare the performance of different intelligent agents.
- Analyze the effect of search depth on decision-making and computational cost.
- Automatically detect winning, losing, and drawing states.

## Game Description

The Hat Game is a competitive, turn-based game involving two players. The game progresses as players perform legal actions according to the current board configuration.

### Game Elements

The main elements of the game include:

- **Board:** Represents the current game environment.
- **Players:** The two competing participants.
- **Hats:** Game pieces used by the players.
- **Bricks:** Structural elements involved in hat placement.
- **Occupied hats:** Hats that are currently placed in an occupied position.
- **Resting hats:** Hats that are temporarily in the resting state.

### Game Mechanics

The game implementation handles the placement and movement of game elements according to the defined rules.

When a resting hat is returned to an occupied state, a new brick is placed underneath it. The resulting hat-and-brick structure can then be placed in any position that satisfies the legal placement conditions.

Each action changes the current game state and may affect the available actions in subsequent turns.

### Legal Actions

A legal action must satisfy the constraints imposed by the game rules and the current board state.

The intelligent agents consider valid actions when selecting their moves. Invalid actions must be excluded from the decision-making process.

### Game Outcomes

A completed game has three possible outcomes:

- **Win:** A player satisfies one of the defined winning conditions.
- **Loss:** The opposing player satisfies a winning condition.
- **Draw:** The game ends without either player satisfying a winning condition.

## Game State Representation

The game is modeled as a collection of states and actions.

A state contains the information required to describe the current situation of the game and determine which actions are available.

Conceptually, a game state includes:

- The current board configuration.
- The placement and status of hats.
- The placement of bricks.
- The current player.
- Information required to determine legal actions and game outcomes.

The state representation allows intelligent agents to evaluate alternative moves and explore possible future game configurations.

### State Transition

A state transition occurs when a player performs a legal action.

The general state transition process is:

1. Identify the current game state.
2. Generate all applicable legal actions.
3. Select an action.
4. Apply the action to the game state.
5. Check the resulting state for winning conditions.
6. Continue the game if it has not ended.

## Artificial Intelligence Approaches

### 1. Greedy Decision-Making

A greedy approach selects an action based on the estimated quality of the resulting state.

Each available action is evaluated, and the action with the highest estimated value is preferred.

The general decision-making process consists of:

1. Generating legal actions.
2. Evaluating candidate states.
3. Comparing their evaluation scores.
4. Selecting the most promising action.
5. Applying the selected action.

Greedy decision-making is relatively efficient, but its quality depends on the accuracy of the evaluation function. A locally favorable action may not always lead to the best long-term outcome.

### 2. Game Tree Search

Game tree search represents possible future states as a tree of actions and outcomes.

Each node represents a game state, while each edge represents an action that transitions between two states.

The search depth determines how far the agent investigates possible future moves.

A greater search depth can provide more information about future outcomes, but it generally requires more computation.

### 3. Heuristic Evaluation Function

The heuristic evaluation function estimates the quality of a game state using manually designed evaluation criteria.

Its purpose is to guide the agent toward favorable positions when the final outcome cannot be determined directly.

A heuristic evaluation function can be expressed conceptually as a weighted combination of game-state features:

```text
Evaluation(State) = w1 × f1(State) + ... + wn × fn(State)
```

Where:

- `State` represents the current game state.
- `fi` represents an evaluation feature.
- `wi` represents the weight associated with that feature.

The effectiveness of the heuristic agent depends on how accurately its evaluation criteria represent advantageous game positions.

### 4. Learned Evaluation Function

The learned evaluation approach estimates the quality of game states using parameters obtained through a learning process.

Unlike manually designed evaluation criteria, learned evaluation uses information obtained from data to assess game states.

The main purpose of this approach is to investigate whether a learned evaluation function can improve decision-making compared with the heuristic baseline.

### 5. Agent Comparison

The project compares two intelligent agents:

| Agent | Evaluation Method |
|---|---|
| Heuristic Agent | Manually designed heuristic evaluation |
| Learned Agent | Learned game-state evaluation |

Both agents operate under the same game rules and can be evaluated using the same search-depth configuration.

## System Architecture

The project can be divided into the following functional components:

| Component | Responsibility |
|---|---|
| Game Engine | Manages game rules and state transitions |
| State Representation | Stores the current game configuration |
| Action Generation | Identifies available legal actions |
| Terminal State Detection | Determines whether the game has ended |
| Search Algorithm | Explores candidate actions and future states |
| Heuristic Evaluation | Estimates state quality using predefined criteria |
| Learned Evaluation | Estimates state quality using learned parameters |
| Evaluation System | Runs automated matches and records outcomes |

The general interaction between these components is:

```mermaid
flowchart TD
    A[Current Game State] --> B[Generate Legal Actions]
    B --> C[Search Candidate States]
    C --> D{Evaluation Method}
    D --> E[Heuristic Evaluation]
    D --> F[Learned Evaluation]
    E --> G[Select Action]
    F --> G
    G --> H[Update Game State]
    H --> I{Game Over?}
    I -->|No| A
    I -->|Yes| J[Record Result]
```

## Installation

### Prerequisites

- Python 3
- Git, if cloning the repository
- Python dependencies required by the implementation

### Setup

Clone the repository using its GitHub URL and navigate to the project directory:

```bash
git clone <repository-url>
cd hat-game
```

Creating a virtual environment is recommended:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project dependencies according to the repository's dependency configuration.

## Running the Evaluation

The `compare_eval.py` script performs an automated comparison between the heuristic and learned agents.

Run the following command from the project directory:

```bash
python compare_eval.py --pairs 50 --depth 2
```

### Command-Line Arguments

| Argument | Description | Example |
|---|---|---|
| `--pairs` | Number of match pairs | `50` |
| `--depth` | Game tree search depth | `2` |

Each pair consists of two games in which the agents exchange player positions.

This allows both agents to participate as Player 1 and Player 2, reducing potential bias associated with player order.

For 50 pairs, a total of 100 games are scheduled.

### Example Output

```text
Pair 1/50 | Learned player: 1 | Winner: draw
Pair 1/50 | Learned player: 2 | Winner: heuristic
Pair 2/50 | Learned player: 1 | Winner: learned
Pair 2/50 | Learned player: 2 | Winner: heuristic
Pair 3/50 | Learned player: 1 | Winner: learned
Pair 3/50 | Learned player: 2 | Winner: heuristic
```

The output identifies the current match pair, the player position assigned to the learned agent, and the result of each game.

## Performance Evaluation

The evaluation process measures the effectiveness of the learned and heuristic evaluation functions by comparing their performance across multiple games.

### Evaluation Metrics

The following metrics can be used to analyze the results:

- Total number of games
- Number of heuristic agent wins
- Number of learned agent wins
- Number of draws
- Win rate of each agent
- Performance in each player position

The win rate is calculated as:

```text
Win Rate (%) = (Number of Wins / Total Games) × 100
```

The draw rate is calculated as:

```text
Draw Rate (%) = (Number of Draws / Total Games) × 100
```

### Experimental Configuration

| Parameter | Value |
|---|---|
| Number of match pairs | 50 |
| Total games | 100 |
| Search depth | 2 |
| Compared agents | Heuristic and Learned |
| Player positions | Alternated |

Evaluating both agents across multiple games provides a more informative comparison than relying on the outcome of a single match.

Different search depths can also be used to investigate the relationship between decision quality and computational cost.

## Testing and Validation

The main behaviors to validate include:

- Correct game-state initialization.
- Legal action generation.
- Rejection of invalid actions.
- Correct placement of hats and bricks.
- Valid reactivation of resting hats.
- Correct state transitions.
- Accurate detection of winning conditions.
- Accurate handling of draws.
- Consistent evaluation of game states.
- Correct player position alternation during automated matches.

## Limitations

The quality of the intelligent agents depends on several factors:

- Accuracy of the evaluation functions.
- Search depth.
- Computational complexity of exploring possible states.
- Quality and coverage of the data used for learned evaluation.
- Accuracy of the implemented game rules.

A stronger evaluation function does not necessarily guarantee better performance in every game configuration.

## Future Improvements

Possible extensions of the project include:

- Improving the heuristic evaluation criteria.
- Expanding the training dataset for learned evaluation.
- Experimenting with different learning models.
- Optimizing game tree search.
- Evaluating agents at different search depths.
- Comparing execution time and computational efficiency.
- Developing a graphical interface for interactive gameplay.
- Visualizing game states and agent decisions.
- Performing more extensive statistical analysis of match results.

## Technologies and Concepts

- Python
- Artificial Intelligence
- Greedy Algorithms
- Adversarial Search
- Game Tree Search
- State Space Representation
- Heuristic Functions
- Machine Learning
- Automated Agent Evaluation

## Author

**Partow Roshani**

Artificial Intelligence Course  
Fall 2026

**Course Instructor:** Dr. Katanforoush

## Acknowledgments

This project was developed as part of the Artificial Intelligence course under the supervision of Dr. Katanforoush during the Fall 2026 semester.
