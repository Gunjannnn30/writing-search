---
title: From AI that responds to AI that acts.
date: 2026-09-01
url: https://gunjanjain30.substack.com/p/from-ai-that-responds-to-ai-that
---

## What “AI Agents” Actually Means (and Why It’s Not Just Hype)

If you’ve spent any time on tech LinkedIn or Twitter lately, you’ve seen the word “agent” attached to everything - agentic workflows, agent frameworks, “we’re going full agent.” It’s become one of those words that gets used so often it stops meaning anything.
So let’s actually define it. No hand-waving.
## The core difference: responding vs. acting
A chatbot answers your question. You ask, it replies, the interaction ends. Every step needs you.
An agent is given a goal, and it figures out the steps to get there - deciding what to do, doing it, checking whether it worked, and adjusting if it didn’t. You’re not directing every move; you’re setting the destination.
That’s the whole shift, really: from AI that responds to AI that acts.
## What actually makes this possible right now
This isn’t a new idea - “autonomous agents” have been discussed in AI research for years. What’s changed is that three pieces have matured enough to make it practical:
1. Tool use. Modern models can call external tools - search the web, run code, query a database, hit an API - and use the results to decide their next move. This is the difference between a model that can only talk about the world and one that can act on it.
2. Memory across steps. An agent working on a multi-step task needs to remember what it already tried, what worked, and what the current state is. Some systems now carry this context across an entire session, or even across multiple sessions - so the agent isn’t starting from zero every time.
3. Shared protocols for connecting to tools. Historically, if you wanted an AI to work with, say, your calendar and your email and your project tracker, someone had to build a custom integration for each one. Standardized protocols (like MCP - Model Context Protocol) are starting to change that, giving agents a common way to plug into external tools and data instead of everyone rebuilding the same wiring.
## A concrete example
Say you ask an agent: “Find me a few good flights to Tokyo next month and draft an email summarizing the options.”
A chatbot would tell you how to search for flights.
An agent would: search flight tools, compare a few, decide which three are worth showing you, draft the email, and - depending on how it’s set up - either send it or hand it back for your review.
The steps in between aren’t scripted by you in advance. The agent is making small decisions along the way, based on what it finds.
## Why this actually matters for you, not just headlines
Here’s the part I think gets missed: the skill that’s becoming valuable isn’t “knowing how to write a good prompt.” That’s already table stakes.
The skill that matters now is knowing how to design a system -
What should the agent be trusted to decide on its own?
Where does a human need to check in before something happens?
What happens when the agent is confidently wrong, and how do you catch that?
That’s a systems-thinking problem, not a prompting problem. And it’s exactly the kind of thing you get better at by building - not by reading about it.
## What I’m doing with this
I’m a 4th-year student, not a professor with this all figured out. I’m learning this the same way most of you probably want to: by building small things, watching them break, and writing down what I learn.
If you’re trying to keep up with AI without drowning in either panic or hype, that’s what this space is for.
-
Got a term you keep hearing but never got a straight explanation for? Reply to this email or drop it in the comments - it might be next issue’s topic.
