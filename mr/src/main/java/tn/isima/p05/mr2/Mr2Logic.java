package tn.isima.p05.mr2;

import java.util.Locale;

/**
 * Logique pure de MR2 (aucune dependance Hadoop) : testable sans cluster, y compris sous Windows.
 * Entree : lignes de sortie de MR1 = parent_asin TAB terme TAB tf_raw.
 */
public final class Mr2Logic {

    private Mr2Logic() {
    }

    /** Ligne MR1 valide. */
    public static final class Row {
        public final String parentAsin;
        public final String term;
        public final long tf;

        Row(String parentAsin, String term, long tf) {
            this.parentAsin = parentAsin;
            this.term = term;
            this.tf = tf;
        }
    }

    /** Retourne null si la ligne est mal formee. */
    public static Row parse(String line) {
        if (line == null) {
            return null;
        }
        String[] f = line.split("\t", -1);
        if (f.length != 3) {
            return null;
        }
        String parentAsin = f[0].trim();
        String term = f[1].trim();
        if (parentAsin.isEmpty() || term.isEmpty() || hasWhitespace(parentAsin) || hasWhitespace(term)) {
            return null;
        }
        long tf;
        try {
            tf = Long.parseLong(f[2].trim());
        } catch (NumberFormatException e) {
            return null;
        }
        if (tf <= 0L) {
            return null;
        }
        return new Row(parentAsin, term, tf);
    }

    /**
     * tfidf = (1 + ln(tf)) * ln((N + 1) / (df + 1)).
     * StrictMath garantit les memes resultats sur toutes les JVM (reproductibilite entre machines).
     */
    public static double tfidf(long tf, long df, long n) {
        return (1.0 + StrictMath.log((double) tf)) * StrictMath.log((double) (n + 1L) / (double) (df + 1L));
    }

    /** Controle 1 <= df <= N. */
    public static boolean dfInRange(long df, long n) {
        return df >= 1L && df <= n;
    }

    public static boolean isFinite(double v) {
        return !Double.isNaN(v) && !Double.isInfinite(v);
    }

    /** Format fixe a 6 decimales, independant de la langue du systeme. */
    public static String format(double v) {
        return String.format(Locale.ROOT, "%.6f", v);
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
