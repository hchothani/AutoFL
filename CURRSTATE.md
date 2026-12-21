This AutoFL Research Project is meant to simulate a novel Continiual Federated Learning Framework I designed.

It is a solution for a novel scenario wherein:
  We have a singular RSU in a region, and we have cars with local models come in and out of the region
  to do federated continual learning to optimize a model in that region for all the contexts. We come up with a way
  wherein we assume stateless vehicles since we can't depend on the same vehicles coming back in and we want a model that is able to continually learn new scenarios
  like rainy, sunny, say if some construction is happening. To be able to learn continually and adapt to contexts. Each vehicle gets the best model for the context possible to navigate the place and in return contributes to learning.
  It is a novel scenario since you can't depend on any persistent information or data.

  We simulate this using class incremental phases wherein the server has to identify context switches through prototypes. 

The Solution is briefly as follows:
  We split the model into Base Model + LoRa Parameters. A vehicle joins, it trains on its piece of data for that phase, sends params to the server, the server updates the global base model slowly and identifies the context by cosine distance comparison. It either creates a new one if distance against all currently identified
  contexts is greater than a threshold, and merges at a fast rate with the current LoRA Adapter of a context if one matches. Now there is a lot of nuance in between that I need to completely understand wherein prototypes might be normalized and/or compressed. .I need to understand what is needed, what ensures this method works for all models and dataset combinations.
  So we have n number of context and an adapter for each context. 

That is in extremely brief the story we are buillding and solving.

Another thing to note is that since it is a niche scenario, we are comming up with a fair evaluation system, Please analyze what we have and let me know if it is the right way to go.

Current State:
  The Repository is in a bit of a mess and needs a ton of housekeeping. Most recently we implemented the ability for our framework to be able to identify and group conntexts correctly and have phase 1 accuracy be maintained even in phase 2-5 and so on by normalizing prototypes, compressing prototypes (unsure if it helps) etc but now it works correctly.
  There is a lot of legaacy code, some is being used, some is not. We need to understand whaat is useful, what needs to be removed. We were just running all combinations of different portions to understand what is going on.


The Rough Plan:
  I want to do a lot of housekeeping and maintenance and get the Repo to a point wherein we mostly only have to do tests. I want to extend config and implement all the necessary features to be able to conduct isolation tests on our multiple components of the framwork (sync, async; context; lora; round_robin selection; prototype normalizatoin; evaluation logit normalization individual; evluatio aggregate logit normalization) essentially everything and then conduct isolation tests to understand impact of each in all scenarios (iid, niid, different dataset and model combinations)

  Then I need to implement SOTA strategies that can potentially run in our niche scenario. starting from sync to async and everything. We need to systematically through runs build proof on why we are the best in this scenario. why async is needed, why sota fails and what portions of our framework help with what.

  Keep in mind we are bilding for a A* confnerence.


After understanding everything thoroughly, lets first begin housekeeping with the current state, outline what needs to be implemented incrementally and do it properly step by step. 
