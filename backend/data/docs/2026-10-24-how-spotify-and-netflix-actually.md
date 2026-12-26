---
title: How Spotify and Netflix Actually Decide What You See Next
date: 2026-10-24
url: https://gunjanjain30.substack.com/p/how-spotify-and-netflix-actually
---

A few weeks ago I wrote about how Spotify figures out which songs sound similar - by turning music into numbers and comparing the numbers.
But that's only half the story.
Knowing two songs sound alike doesn't tell Spotify which one to put in your Discover Weekly. And Netflix doesn't just know which movies are similar - it decides, out of thousands of titles, which dozen make it onto your home screen.
So how does a platform actually decide what you see next?
The answer is a funnel, and it works the same way at Spotify, Netflix, YouTube, and pretty much every product you use. Once you see it, you can't unsee it.

## Step 1: Collect signals about you
Before a platform can recommend anything, it needs to know what you like. And it mostly doesn't ask.
It watches.
What you played all the way through. What you skipped in the first ten seconds. What you saved, replayed, added to a playlist, rated, or abandoned halfway. What time of day you listen. What you searched for but didn't click.
Notice something: none of this is a survey. Your behavior is the survey - and unlike a survey, it doesn't lie. You might say you love documentaries. Netflix believes the three reality shows you binged last weekend.
This is the first PM lesson: recommendation systems are built on revealed preferences, not stated ones.

## Step 2: Turn everything into numbers
Next, the platform converts both you and its entire catalog into the same language: embeddings.
I covered this in the Spotify post - an embedding is a list of numbers that captures what something is like. Songs with similar characteristics end up close together in this mathematical space.
Here's the key addition: users get embeddings too. Your listening history gets compressed into a set of numbers that represents your taste. Now "what should we recommend?" becomes a geometry problem: which items sit close to this user?

## Step 3: Candidate generation - the wide net
Now comes the part most people don't know exists.
Spotify can't score all 100 million songs for you every time you open the app. That would be way too slow. So recommendations happen in two stages, and the first stage is about speed, not accuracy.
Candidate generation quickly pulls a few hundred plausible options from the entire catalog, using cheap shortcuts:

Items close to your taste embedding

What people similar to you enjoyed

New or trending items you haven't seen
Think of it as a recruiter doing a first pass through a giant pile of resumes. The goal isn't to pick the winner. It's to make sure the winner is somewhere in the shortlist.
## Step 4: Ranking - the careful pass
Now the second stage. A heavier, more expensive model scores just those few hundred candidates and sorts them.
This model can afford to consider much more: your recent behavior (what you listened to this morning matters more than last year), the context (time of day, device), and predictions like "probability you'll play this for more than 30 seconds."
The top of that ranked list is what you see.

Candidate generation, then ranking. Wide net, then careful pass. That two-stage funnel is the single most useful mental model a PM can have about recommendations - because almost every product decision lives in one of the two stages.
## Step 5: The feedback loop - and why your recommendations shift
Here's where it gets interesting. Your behavior in response to recommendations becomes new training data.
Watch a recommended show, and the system learns "more like this." Skip five in a row, and it adjusts. Your home screen tomorrow is partly a result of what you did today.

This creates a real risk: the echo chamber. If the system only shows you what you already like, it never learns what else you might love. So platforms deliberately mix in exploration - a small share of recommendations that are experiments, not safe bets. Netflix testing an unfamiliar genre on your home screen isn't a mistake. It's the system gathering data about you.
Exploitation (show what we know works) versus exploration (test what might work) is a trade-off every recommendation product has to tune. Too much exploitation and the product feels stale. Too much exploration and it feels random.
## Why this matters for PMs
This is the part I'd flag for anyone going into product.
Recommendations are never just a model problem. They're a business problem wearing a model's clothes.
The metric question: what is the model actually optimizing for? Clicks? Watch time? Retention? Spotify optimizing for discovery makes a different product than one optimizing for plays. Netflix cares less about what you click than whether you stay subscribed. The model serves whatever metric you choose - so choosing it is a product decision, not an engineering one.
The cold-start question: what do you show a brand-new user with zero history? Or a brand-new item no one has interacted with? Every platform has to solve day one before it can solve day one hundred.
The trust question: users blame the product when recommendations feel off, even when the model did exactly what it was designed to do. Recommending "more of what you engaged with" can surface things users regret engaging with. Alignment between "what the metric rewards" and "what the user actually wants" is a PM problem.
## The bigger idea
A recommendation system looks like one feature. It's really five: signal collection, embeddings, candidate generation, ranking, and a feedback loop - each with its own product trade-offs.
The companies that win at recommendations don't necessarily have better algorithms. They have better answers to the questions around the algorithm: what to measure, when to explore, how to handle new users, and how to keep the feedback loop healthy.
Those are PM questions. And that two-stage funnel in your head now is how you start answering them.
## What I'm doing with this
I'm a 4th-year student learning AI product management in public - one concept, one teardown at a time. Next up, I'm applying this exact framework to a product I use daily. Which one should I tear down - Swiggy's food recommendations or YouTube's home feed? Drop your vote in the comments.
