---
layout: post
title:  "LLMs playing 20 Questions"
date:   2026-12-29
comments: true
description: Does a model pick its animal at the start, or make it up as it goes? A thought experiment from 2023, tested.
---

I found myself interested in digital minds over the last couple of years, and after doing the introductory [Cambridge Digital Minds](https://digitalminds.cam/course/) course in the spring, I read the excellent [Emerging Questions in AI Welfare](https://www.cambridge.org/core/elements/emerging-questions-in-ai-welfare/96339C532CF4ED8BDDE3F3CEF4CD29F9) by Geoff Keeling and Winnie Street, during a languid summer break in Italy.

They refer to a thought experiment that Murray Shanahan, Kyle McDonell and Laria Reynolds [proposed](https://arxiv.org/abs/2305.16367) back in 2023.[^roleplay] In their paper, the authors suggest that, rather than anthropomorphizing LLMs, it might be more useful to consider them as role-players. They suggest that, for instance, when playing a game of 20 Questions (“guess the animal I’m thinking of…”), an LLM wouldn’t think of an answer up-front and then answer questions relative to their answer - but rather maintain a superposition of all possible answers, and only commit later.

This struck me as something interesting to investigate, that might be a useful way to (a) focus some mech-interp effort and learning around a specific, well-scoped project (b) investigate how to use LLMs to do the work. For the latter, I wanted to find the right point in the line between “outsourcing all the thinking” and “doing it myself unaided” - I’d hope that modern models can be useful to me, but I don’t want to offload all the work… and I **definitely** want to be able to stand behind anything I conclude. There’s nothing earth-shattering or surprising in my approach or the results here, I think - though working through it and seeing it up close has challenged my own views of how *useful* it might be, or not be, to anthropomorphize (which is distinct from how *accurate* that anthropomorphization might be, of course).

You can find the project [here](https://github.com/twhume/20questions), and the writeup [here](https://github.com/twhume/20questions/blob/main/doc/paper.pdf) - I’m planning to submit to Arxiv too. I found I could confirm Shanahan et al’s instincts with some behavioral tests; looking inside the models using the Jacobian lens technique, I was able to see something consistent with “the model maintaining a list of valid candidates”, but I wasn’t able to conclude that this list had a causal effect (i.e. I didn’t find a way to push a model reliably towards an answer, without an intervention in later layers which I would fear is veering towards word-swapping rather than driving a change in underlying choice).

I restarted this project a number of times, definitely feeling a pattern of models being endlessly additive (overcomplicating the write-up or experiments), or insufficiently diligent in their analyses (towards the end of the project, a couple of rounds of review - including one where I asked explicitly for an adversarial view - shed light on missing analyses or overly strong conclusions). I ended up creating a simple Markdown editor which highlights differences from git history, to satisfy myself that I fully understood and approved any changes being made by a model. (On a tangent: increasingly I find that creating the tools I need is preferable to finding something on-the-shelf)

I don’t feel I’m at the end of my learning to use these models for research and writing, but I am hopeful that the next project I take on will go a little more smoothly for having established some tooling and good practice…

[^roleplay]: Shanahan, McDonell and Reynolds, [Role-Play with Large Language Models](https://arxiv.org/abs/2305.16367), 2023.
