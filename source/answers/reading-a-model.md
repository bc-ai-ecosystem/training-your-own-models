### Choose a model by its actual structure and files

**Sixteen key heads.** Keys and values each grow from 1,024 × 1,024 to 1,024 × 2,048, so each gains 1,048,576 weights. That is 2,097,152 per layer and 58,720,256 over 28 layers, about 10% more model.

**A "1B" card.** Input table: 256,000 × 2,048 = 524,288,000. Untied, so the output head costs the same again: 1,048,576,000 in total. Either the layers are nearly free, or "1B" does not count what you will load. Open the file and find out.

**Your own model.** In Qwen3-0.6B the feed-forward maps are the largest group, then attention, then the embedding table. In Gemma 3 270M the published split puts the embeddings first. A failure usually means an unknown model type, a missing `num_hidden_layers` because the settings sit inside a nested text configuration, or several components in one repository. Each is worth knowing before you plan a training run.

**Convolution or linear.** The convolution has 3 × 3 × 512 × 512 = 2,359,296 weights. The linear layer has 25,088 × 4,096 = 102,760,448, more than forty times as many. "Mostly convolutional" describes the drawing, not the parameters.
