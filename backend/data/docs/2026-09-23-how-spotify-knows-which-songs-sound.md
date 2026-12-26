---
title: How Spotify Knows Which Songs Sound Similar
date: 2026-09-23
url: https://gunjanjain30.substack.com/p/how-spotify-knows-which-songs-sound
---

I was listening to Spotify recently and started wondering about something surprisingly simple:
How does Spotify know that two songs sound similar?
Think about what happens when you listen to a new song.
You might immediately think:
“This sounds like something I’ve heard before.”
Maybe the beat feels similar. Maybe the singer’s voice reminds you of another artist. Maybe the instruments, rhythm, or overall mood feel familiar.
Your brain does this almost automatically.
But a computer doesn’t hear music the way we do.
So how does a machine figure it out?
The answer starts by turning sound into data.

## Step 1: Turning music into a picture
A song starts as an audio signal.
An audio signal is basically a mathematical representation of the changes in air pressure that happen when sound is produced.
But looking at the raw audio signal isn’t particularly useful for understanding music.
So we can transform it into something called a spectrogram.
A spectrogram is a visual representation of sound.
It shows:

Time: when something happens in the song

Frequency: the different sound frequencies present

Energy: how strong those frequencies are
You can think of it as a map of the sound.

Instead of seeing a song as
“music”
The computer now sees patterns in numbers.
Those patterns can reveal things about the audio, such as rhythm, instruments, and other characteristics.

## Step 2: Let machine learning find the patterns.
Now we have a representation of the song.
But we still need a way for a computer to understand those patterns.
This is where machine learning comes in.
Machine learning is a way of training computers to recognize patterns from data instead of explicitly programming every rule.
A model can analyze large amounts of audio and learn patterns associated with things like
Rhythm
How the beats are arranged throughout the song.
Timbre
The quality or “texture” of a sound.
For example, a guitar and a piano can play the same note, but they sound different. That difference is related to timbre.
Tempo
How fast the song is.
Harmony
How different notes and chords work together.

The important part is that the model doesn’t necessarily need us to manually tell it every characteristic.
With enough training data, it can learn useful patterns itself.

## Step 3: Turning a song into a vector
This is where things get a little more mathematical.
The machine-learning model can convert the information it has learned about a song into something called an embedding.
An embedding is simply a way of representing complex information as a list of numbers.
For example, imagine that a very simplified song representation looked like this:
[0.21, 0.84, 0.13, 0.67, 0.42...]

Real embeddings contain many more dimensions than this.
You can think of an embedding as a kind of mathematical fingerprint.
The song is no longer represented as just audio.
It is represented as a position in a mathematical space.

## Step 4: Finding songs that are close together
Now imagine doing this for millions of songs.
Every song gets its own vector.
Songs with similar characteristics can end up closer together in this mathematical space.
This is where similarity measures become useful.
One common measure is called cosine similarity.
Don’t let the name make it sound complicated.
Cosine similarity is essentially a mathematical way of asking:
“Are these two vectors pointing in a similar direction?”
If the vectors are very similar, the similarity score is high.
If they are very different, the score is lower.

So instead of asking a computer:

“Do these songs sound similar?”
We can turn the problem into:

“How similar are the mathematical representations of these songs?”
That is a much easier problem for a computer to calculate at scale.

## But there is a catch.
This is where the Spotify story gets more interesting.
Song similarity isn’t necessarily the same thing as recommendation similarity.
Two songs might sound similar but never be recommended together.
And two songs that sound completely different might still appear next to each other in your recommendations.
Why?
Because recommendation systems can use more than just the sound of a song.
They can also learn from things such as

What people listen to

Which songs are played together

What users skip

What users save

Artists and albums

Other information about the music

Patterns between different listeners
Imagine thousands of people listening to Song A.
A large number of those same people also listen to Song B.
Even if Song A and Song B sound quite different, the system may discover a relationship between them.
This creates another kind of similarity.
Not:
“These songs sound alike.”
But:
“People who like this song often like that song.”
And that distinction is important.

## The bigger idea
What initially looks like a simple feature of Spotify is actually a combination of several interesting ideas in machine learning.
Music can be converted into numerical representations.
Those representations can be compared mathematically.
User behavior can reveal relationships between songs.
And recommendation systems can combine these signals to make predictions about what you might want to hear next.
The interesting part isn’t that Spotify can “understand music” exactly like a human.
It doesn’t need to.
It only needs to find useful patterns in enormous amounts of data.
And that is one of the things I find fascinating about machine learning.
Sometimes, the computer doesn’t need to understand something the way we do.
It just needs to find a mathematical representation that allows it to make useful predictions.
That idea extends far beyond music.
The same basic concept of turning complex information into numerical representations appears in areas like images, text, search, recommendation systems, and modern AI.
So the next time Spotify recommends a song that feels strangely familiar, there is a good chance that somewhere behind that recommendation is a lot of mathematics turning sound and human behavior into patterns.
And suddenly, your playlist becomes a little more interesting.
