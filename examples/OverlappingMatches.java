// Run from the repository root with a JDK (11+) using java examples/OverlappingMatches.java
// The submitted method is from data/train_data.json, line 237. The inputs and
// reference counter below are teaching aids, independent of any model evaluation.
public class OverlappingMatches {
    public int howManyTimes(String string, String substring) {
        return string.length() / substring.length();
    }

    // Move forward by one position after a match so overlaps still count.
    static int countMatches(String text, String part) {
        if (part.isEmpty()) {
            throw new IllegalArgumentException("Use a nonempty substring");
        }
        int count = 0;
        for (int start = 0; start <= text.length() - part.length(); start++) {
            if (text.startsWith(part, start)) {
                count++;
            }
        }
        return count;
    }

    public static void main(String[] args) {
        OverlappingMatches submission = new OverlappingMatches();
        String part = "aa";
        System.out.println("Count overlapping occurrences of \"" + part + "\"");
        System.out.printf("%-10s%11s%11s%n", "Input", "Submission", "Expected");
        for (String text : new String[] {"aaaa", "aabb", "bbbb"}) {
            System.out.printf("%-10s%11d%11d%n", text,
                    submission.howManyTimes(text, part), countMatches(text, part));
        }
    }
}
