## **Neuroevolution of Augmenting Topologies or NEAT**

This technique uses evolutionary concepts to create an ai.

For example, an agent (or instantiated ai) is created with random parameters.
The ai then does its task and is judged on its performance. This is called fitness.
For each training iteration (or generation) there are many agents and the agents that perform better than most of the others are brought to the next generation and mutated. These mutated agents are called children and they replace the weaker agents from the previous generation.

After many generations the ai starts to noticeably improve at the task it was given.

## **NEAT-Python**
Neat python uses a config file to specify the structure and changing parameters of each agent.

The config can be loaded with
```python 
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     config_file)
```

A population is used in NEAT-Python to instantiate all agents
To create a population
```python
p = neat.Population(config)
```

The population can be trained by passing a reference to a fitness function
_NOTE_
```python
# Function call
my_func()

#function reference
my_func     # No parenthesis
```

You can pass a fitness function along with maximum generations to the population with
```python
# This will run up to 300 generations.
# The training will stop if the fitness 
# threshold is passed given from the config file.
# The run function returns the best agent from training.
p.run(my_fitness_func, 300)
```

The run function calls the fitness function by passing genomes and config into the fitness function
With these you can train like so
```python
def my_fitness_func(genomes, config):
    # Iterate through every agent in population
    for genome_id, genome in genomes:
        genome.fitness = 10.0
        # Create a neural network with genome parameters
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        for task, expected in zip(task_list, expected_list)
            output = net.activate(task)
            # Lowers agent fitness based on how far it was from expected output
            # The config file specifies if the agents will try to maximize or minimize the fitness
            genome.fitness -= (output[0] - expected[0]) ** 2
```



