# This script generates a PGM file representing a 'jellyfish' pattern. The image
# is bounded by an n x n box.

m = 4 # n = 2^m is side length of bounding box
width = 2 # width of jellyfish components
gap = 1 # gap between 'tentacles' of jellyfish
output = "jellyfish.pgm"

if length(ARGS) >= 1
    m = parse(Int, ARGS[1])
end
if length(ARGS) >= 2
    output = ARGS[2]
end

n = 2^m

f = open(output; write=true)

nlines = div(n-width, width + gap) + 1 # number of lines in snake

# Image header
println(f, "P2")
println(f, n, " ", n)
println(f, "255")

# Data
# First line of jellyfish ('body')
for w in 1:width
    for x in 1:n
        print(f, "255\t")
    end
    println(f)
end

# 'tentacles'
for y in 1:(n-1)
    for line in 1:(nlines)
        print(f, "255\t255\t0\t")
    end
    for x in 1:(n - (nlines)*(width + gap))
        print(f, "0\t")
    end
    println(f)
end