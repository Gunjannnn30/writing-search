---
title: AI Can Find 20-Year-Old Bugs… But It’s Not What You Think
date: 2026-04-21
url: https://gunjanjain30.substack.com/p/ai-can-find-20-year-old-bugs-but
---

## The truth about “AI that can find bugs better than humans”

When Anthropic released Claude Mythos, people reacted fast.
Some said:

“AI can hack anything”

“Developers are no longer needed”

“This is dangerous”
But when you look closely, the real story is more practical and honestly more useful.

## What actually happened 
The system helped find real bugs in important software:

A FreeBSD bug → around 17 years old

A Linux kernel bug → around 23 years old

An OpenBSD bug → around 27 years old

A Firefox engine bug → very high severity (CVSS ~9.8)
These are not small apps. These are core systems used worldwide.
 Important:

These bugs were already reviewed by experts

They still stayed hidden for years

## But the big claims need context
You might have seen:

“Thousands of severe vulnerabilities”
Here’s the reality:

Only ~198 bugs were actually reviewed by humans

“Thousands” is an estimate based on a small sample

About 89% of reviewed cases matched severity expectations
So yes:

the work is real

but the scale is often overstated

## Cost and accessibility

Some bugs were found using less than $1,000 worth of compute

Larger experiments cost around $20,000 total

Even small AI models (3.6B) found similar bugs

Cost of small models: ~$0.11 per million tokens
 Meaning:

This is not only for big companies

Smaller teams can also do this

## First, understand bugs in the simplest way

Bug → something is wrong in code

Vulnerability → bug that can be attacked

Exploit → how someone uses that bug

## Easy real-life analogy
Think of a water tank system:

Pipe A allows 1000 liters of water

Pipe B can only handle 300 liters
Individually:

both pipes are fine
Together:

pipe B bursts
That is exactly how many software bugs happen.

## Why these bugs survive for years
Because they are not obvious.
Most long-term bugs:

don’t crash immediately

don’t look wrong in one file

exist across multiple parts
Example:

Old code assumes: “input will be small”

New code allows: “input can be large”
Nobody connects both.

## Why traditional tools miss them
## 1. Fuzzing (random testing)

Sends random data

waits for crash
Good for:

simple bugs
Bad for:

logical issues

multi-step conditions

## 2. Static tools (pattern checking)

checks known patterns
Good for:

common vulnerabilities
Bad for:

new or complex bugs

## What AI does differently 
AI asks:

“Does this system make sense overall?”
Instead of:

just checking parts

it connects parts

## Very easy example
Let’s say:

Developer writes: “max users = 100”

Another system allows: “add 500 users”
AI notices:

This doesn’t match
Humans might miss it if they see only one side.

## How AI actually finds bugs 
## Step 1: Learning
AI has seen:

millions of programs

thousands of bugs
So it knows:

what “normal” looks like

what “suspicious” looks like

## Step 2: Understanding
It tries to understand:

what each function does

what it expects

## Step 3: Following data
It tracks:

input → processing → output

## Step 4: Connecting files
Example:

File A → expects small data

File B → sends large data
AI connects them.

## Step 5: Testing ideas
It imagines:

What if input is huge?

What if two users interact?

What if edge cases happen?

## Step 6: Finding mismatch
If logic doesn’t match → bug

## Real technical example 
In one real case:

system allowed ~400 bytes input

function used 128-byte buffer
Result:

272 bytes overflow
This can:

overwrite memory

change program flow

allow attackers control

## Another easy example
Imagine:

ATM allows withdrawal = ₹50,000

account system only tracks = ₹10,000
Result:

mismatch → money loss
Same logic applies in code.

## Why AI is good at this
Because it:

reads everything consistently

connects multiple parts

doesn’t forget assumptions

## But AI has real limitations
## 1. False positives

sometimes says “this is a bug” when it’s not
Example:

flags safe code as dangerous

## 2. Needs human validation

experts must confirm results

## 3. Not fully independent

humans gave hints in real cases

guided the process

## 4. Doesn’t guarantee coverage

may miss some bugs

## Important research finding
In testing:

8 different AI models were tested

all 8 found the same bug

even small models succeeded
 Meaning:

The model alone is not the magic

## The real power = system
Claude Mythos worked inside a system that included:

code search tools

ranking systems

execution environments

testing loops
So it’s:

AI + tools + process + Human Guidance

## About “AI hacking systems”
Some claims were misleading.
Example:

Firefox exploits were tested without sandbox security

Real browsers have multiple protection layers
 So:

results look stronger than real-world conditions

## What actually changed 
AI is useful for finding:

hidden logic bugs

cross-system issues

long-term vulnerabilities
It works with:

fuzzers

static tools

human engineers

## Comparison

Fuzzers → break things randomly

Static tools → check known issues

AI → finds hidden mismatches

## Conclusion:
This is not:

AI replacing developers

AI becoming dangerous overnight
This is:

a smarter way to analyze complex systems

a tool that helps humans see deeper

AI finds bugs where different parts of a system don’t agree with each other
