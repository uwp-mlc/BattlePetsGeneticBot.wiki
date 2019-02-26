## **Neuroevolution of Augmenting Topologies or NEAT**

This technique uses evolutionary concepts to create an ai.

For example, an agent (or instantiated ai) is created with random parameters.
The ai then does its task and is judged on its performance. This is called fitness.
For each training iteration (or generation) there are many agents and the agents that perform better than most of the others are brought to the next generation and mutated. These mutated agents are called children and they replace the weaker agents from the previous generation.

After many generations the ai starts to noticeably improve at the task it was given.

**## NEAT-Python**
Neat python uses a config file to specify the structure and changing parameters of each agent.

The config can be loaded with (note)
```python 
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     config_file)```

