package tn.isima.p05.mr1;

import java.util.ArrayList;
import java.util.List;

/**
 * Logique pure de MR1 (aucune dependance Hadoop) : testable sans cluster, y compris sous Windows.
 * Contrat d'entree : une ligne du silver tokens.tsv = review_key TAB parent_asin TAB tokens
 * (tokens separes par des espaces).
 */
public final class Mr1Logic {

    private Mr1Logic() {
    }

    /** Ligne silver valide. */
    public static final class Record {
        public final String reviewKey;
        public final String parentAsin;
        public final String tokens;

        Record(String reviewKey, String parentAsin, String tokens) {
            this.reviewKey = reviewKey;
            this.parentAsin = parentAsin;
            this.tokens = tokens;
        }
    }

    /** Retourne null si la ligne est mal formee (le job la compte et peut s'arreter). */
    public static Record parse(String line) {
        if (line == null) {
            return null;
        }
        String[] f = line.split("\t", 3);
        if (f.length != 3 || f[2].indexOf('\t') >= 0) {
            return null;
        }
        String key = f[0].trim();
        String parentAsin = f[1].trim();
        if (key.isEmpty() || parentAsin.isEmpty() || hasWhitespace(parentAsin)) {
            return null;
        }
        return new Record(key, parentAsin, f[2]);
    }

    /** Decoupe sur l'espace simple, en ignorant les espaces multiples. */
    public static List<String> splitTokens(String tokens) {
        List<String> out = new ArrayList<String>();
        int n = tokens.length();
        int i = 0;
        while (i < n) {
            while (i < n && tokens.charAt(i) == ' ') {
                i++;
            }
            int start = i;
            while (i < n && tokens.charAt(i) != ' ') {
                i++;
            }
            if (i > start) {
                out.add(tokens.substring(start, i));
            }
        }
        return out;
    }

    /** Cle composite (parent_asin, terme) ecrite en texte : parent_asin TAB terme. */
    public static String compositeKey(String parentAsin, String term) {
        return parentAsin + "\t" + term;
    }

    /** Politique de filtrage documentee, appliquee APRES comptage (min_tf = 1 : aucun filtrage). */
    public static boolean keep(long tf, long minTf) {
        return tf >= minTf;
    }

    private static boolean hasWhitespace(String s) {
        for (int i = 0; i < s.length(); i++) {
            if (Character.isWhitespace(s.charAt(i))) {
                return true;
            }
        }
        return false;
    }
}
