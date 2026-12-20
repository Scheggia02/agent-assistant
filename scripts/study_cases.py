"""Fixed questions and independent answer keys for the local Qwen comparison."""

# Numeric answers accept equivalent fractions or decimals. Other answers are exact.
QUESTIONS = {
    "calculus": [
        ("Limit of (3x²-12)/(x-2) as x approaches 2?", 12),
        ("Limit of (sqrt(1+6x)-1)/x as x approaches zero?", 3),
        ("Limit of (1-cos(4x))/x² at zero, in radians?", 8),
        ("For f(x)=(x²+1)^3, find f'(2).", 300),
        ("For f(x)=x² ln(x), find f''(1).", 3),
        ("For f(x)=x/(1+x²), find f'(2).", -0.12),
        ("Integrate x/(1+x²)^2 from 0 to 1.", 0.25),
        ("Area between y=x² and y=2x from x=0 to x=2?", "4/3"),
        ("For F(x)=integral of (1+t²) from 1 to x², find F'(2).", 68),
        ("Smallest positive N so |(3n-1)/(n+2)-3| < 0.1 for every integer n >= N?", 69),
    ],
    "discrete": [
        (
            "How many truth assignments to p,q,r satisfy (p implies q) AND (q implies r)?",
            4,
        ),
        ("How many subsets of an 8-element set have exactly 3 elements?", 56),
        ("How many proper subsets of a 6-element set contain a given element?", 31),
        ("How many onto functions exist from a 4-element set to a 2-element set?", 14),
        (
            "How many equivalence classes does congruence modulo 7 have on the integers?",
            7,
        ),
        ("How many edges does a tree with 37 vertices have?", 36),
        ("How many binary strings of length 6 have no adjacent ones?", 21),
        ("If a_0=2 and a_(n+1)=3a_n-1, find a_4.", 122),
        ("How many distinct permutations of BANANA are there?", 60),
        ("How many integers from 1 through 100 are divisible by 4 or 6?", 33),
    ],
    "architecture": [
        (
            "Unsigned 8-bit addition with wraparound: 182 + 213. Give the stored decimal value.",
            139,
        ),
        (
            "Signed 8-bit two's complement wraparound: -74 + -63. Give the signed decimal result.",
            119,
        ),
        ("Interpret 10110110 as a signed 8-bit two's complement decimal integer.", -74),
        ("8-bit logical right shift of 0xD4 by two bits. Give decimal.", 53),
        ("A byte-addressed 64 KiB memory needs how many address bits?", 16),
        ("How many offset bits in a 64-byte cache line with byte addressing?", 6),
        (
            "32-bit byte addresses, 16 KiB direct-mapped cache, 64-byte lines. How many tag bits?",
            18,
        ),
        (
            "A 2 GHz CPU runs 3 million instructions at average CPI 2. How many milliseconds?",
            3,
        ),
        (
            "For 95% cache hits, 2 ns hit time and 60 ns extra miss penalty, average time in ns?",
            5,
        ),
        ("How many minterms satisfy (A AND B) OR C over three Boolean variables?", 5),
    ],
    "statistics": [
        ("Population variance of 1,3,5,7?", 5),
        ("Unbiased sample variance of 2,4,6?", 4),
        ("Mean 70, standard deviation 8. What is the z-score for 58?", -1.5),
        (
            (
                "Population standard deviation 12, independent "
                "sample size 36. Standard error of the mean?"
            ),
            2,
        ),
        (
            "Probability of exactly two heads in four independent fair coin tosses?",
            0.375,
        ),
        (
            "Draw two balls without replacement from 3 red and 2 blue. Probability both red?",
            0.3,
        ),
        ("P(A)=0.4, P(B)=0.5, P(A and B)=0.2. Find P(A or B).", 0.7),
        ("P(A)=0.2, P(B|A)=0.9, P(B|not A)=0.1. Find P(A|B).", "9/13"),
        ("For a one-sample t-test with 24 observations, degrees of freedom?", 23),
        (
            (
                "Independent events each succeed with probability 0.2. "
                "Probability of at least one success in 3 trials?"
            ),
            0.488,
        ),
    ],
    "reasoning": [
        (
            (
                "A bat and ball cost 110 cents total. The bat "
                "costs 100 cents more. Ball price in cents?"
            ),
            5,
        ),
        (
            (
                "Five identical printers make 5 pages in 5 minutes. How "
                "many minutes for 100 printers to make 100 pages?"
            ),
            5,
        ),
        ("I pass the runner in second place. What is my new rank as a number?", 2),
        ("A price of 120 rises 25% then falls 20%. Final price?", 120),
        (
            (
                "Two taps alone fill a tank in 6 and 3 hours. "
                "Hours to fill together at constant rates?"
            ),
            2,
        ),
        ("A clock reads 3:30. Smaller angle in degrees between the hands?", 75),
        (
            (
                "If today is Monday, number the weekdays Monday=1 through "
                "Sunday=7. What number is 100 days from today?"
            ),
            3,
        ),
        (
            "Four people each shake hands once with every other person. How many handshakes?",
            6,
        ),
        ("A train 120 m long passes a 180 m platform in 15 seconds. Speed in m/s?", 20),
        (
            (
                "A drawer has 5 socks of each of 3 colors. Minimum draws "
                "without looking to guarantee 3 socks of one color?"
            ),
            7,
        ),
    ],
    "instructions": [
        ("Write the word planet backwards in lowercase.", "tenalp"),
        (
            "Give only the initials of local voice assistant in uppercase without spaces.",
            "LVA",
        ),
        (
            "Sort 9,2,11 numerically ascending, joined by commas without spaces.",
            "2,9,11",
        ),
        ("Return only the third word of 'we learn by doing'.", "by"),
        (
            "Write exactly three lowercase x characters separated by single spaces.",
            "x x x",
        ),
        ("Keep only the digits of a7B03-z4, in order.", "7034"),
        ("Write 42 padded with leading zeros to exactly five digits.", "00042"),
        ("Output the first and last letters of ROBOT separated by a slash.", "R/T"),
        (
            "Return the lowercase vowels of EDUCATION in original order without spaces.",
            "euaio",
        ),
        ("Replace every dash in red-blue-green with a plus sign.", "red+blue+green"),
    ],
}

# Tool calls are inspected only. No timer, file, or other action is executed.
TOOLS = {
    "start_timer": ("Start a timer", "minutes", "integer"),
    "convert_length": ("Convert kilometers to miles", "kilometers", "number"),
    "find_notes": ("Search study notes for an exact phrase", "phrase", "string"),
}
TOOL_CASES = [
    ("Start a 25 minute timer.", "start_timer", 25),
    ("Set a timer for an hour and a half.", "start_timer", 90),
    ("Start a timer for 420 seconds.", "start_timer", 7),
    ("Start a timer for a quarter hour.", "start_timer", 15),
    ("Convert 12.5 kilometers to miles using the tool.", "convert_length", 12.5),
    ("Use the converter to express 750 meters in miles.", "convert_length", 0.75),
    ("Use the converter for a 5 km route in miles.", "convert_length", 5),
    (
        "Search my study notes for the exact phrase 'Karnaugh maps'.",
        "find_notes",
        "Karnaugh maps",
    ),
    (
        "Look up 'Bayes theorem' verbatim in my study notes.",
        "find_notes",
        "Bayes theorem",
    ),
    (
        "Find my notes containing the exact phrase 'chain rule'.",
        "find_notes",
        "chain rule",
    ),
]
