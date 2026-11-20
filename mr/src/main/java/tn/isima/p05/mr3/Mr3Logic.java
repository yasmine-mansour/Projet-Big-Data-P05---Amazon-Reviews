package tn.isima.p05.mr3;

import java.math.BigDecimal;
import java.util.Locale;

/**
 * Logique pure de MR3 (aucune dependance Hadoop) : testable sans cluster, y compris sous Windows.
 * Entree : lignes du silver ratings.tsv = review_key TAB parent_asin TAB YYYY-MM TAB rating.
 * Les notes sont manipulees en DIXIEMES entiers (4.0 -> 40) : les sommes sont exactes et
 * reproductibles, sans erreur d'arrondi flottant.
 */
public final class Mr3Logic {

    public static final int MIN_YEAR = 1990;
    public static final int MAX_YEAR = 2099;
    public static final int CLASS_LOW = 0;
    public static final int CLASS_NEUTRAL = 1;
    public static final int CLASS_HIGH = 2;

    private Mr3Logic() {
    }

    public enum Reject {
        MALFORMED, BAD_MONTH, RATING_OUT_OF_RANGE
    }

    /** Avis valide. */
    public static final class Review {
        public final String parentAsin;
        public final String month;
        public final int ratingTenths;

        Review(String parentAsin, String month, int ratingTenths) {
            this.parentAsin = parentAsin;
            this.month = month;
            this.ratingTenths = ratingTenths;
        }
    }

    /** Resultat d'analyse : soit un avis, soit un motif de rejet. */
    public static final class Parsed {
        public final Review review;
        public final Reject reject;

        private Parsed(Review review, Reject reject) {
            this.review = review;
            this.reject = reject;
        }
    }

    public static Parsed parse(String line) {
        if (line == null) {
            return new Parsed(null, Reject.MALFORMED);
        }
        String[] f = line.split("\t", -1);
        if (f.length != 4) {
            return new Parsed(null, Reject.MALFORMED);
        }
        String key = f[0].trim();
        String parentAsin = f[1].trim();
        String month = f[2].trim();
        String rating = f[3].trim();
        if (key.isEmpty() || parentAsin.isEmpty() || hasWhitespace(parentAsin)) {
            return new Parsed(null, Reject.MALFORMED);
        }
        if (!validMonth(month)) {
            return new Parsed(null, Reject.BAD_MONTH);
        }
        BigDecimal tenths;
        try {
            tenths = new BigDecimal(rating).movePointRight(1);
        } catch (NumberFormatException e) {
            return new Parsed(null, Reject.MALFORMED);
        }
        if (tenths.stripTrailingZeros().scale() > 0) {
            return new Parsed(null, Reject.MALFORMED); // plus d'une decimale : non representable en dixiemes
        }
        if (tenths.compareTo(BigDecimal.valueOf(10)) < 0 || tenths.compareTo(BigDecimal.valueOf(50)) > 0) {
            return new Parsed(null, Reject.RATING_OUT_OF_RANGE);
        }
        return new Parsed(new Review(parentAsin, month, tenths.intValue()), null);
    }

    /** Format strict YYYY-MM, annee entre 1990 et 2099, mois entre 01 et 12. */
    public static boolean validMonth(String m) {
        if (m == null || m.length() != 7 || m.charAt(4) != '-') {
            return false;
        }
        for (int i = 0; i < 7; i++) {
            if (i != 4 && (m.charAt(i) < '0' || m.charAt(i) > '9')) {
                return false;
            }
        }
        int year = Integer.parseInt(m.substring(0, 4));
        int month = Integer.parseInt(m.substring(5, 7));
        return year >= MIN_YEAR && year <= MAX_YEAR && month >= 1 && month <= 12;
    }

    /** low : notes 1-2 ; neutral : note 3 ; high : notes 4-5 (memes seuils que le silver). */
    public static int classOf(int ratingTenths) {
        if (ratingTenths < 25) {
            return CLASS_LOW;
        }
        if (ratingTenths < 35) {
            return CLASS_NEUTRAL;
        }
        return CLASS_HIGH;
    }

    /** Somme des notes avec une decimale exacte : 90 -> "9.0". */
    public static String formatSum(long sumTenths) {
        return (sumTenths / 10L) + "." + (sumTenths % 10L);
    }

    /** Moyenne calculee a partir des SOMMES (jamais une moyenne de moyennes). */
    public static double mean(long sumTenths, long count) {
        return sumTenths / (10.0 * count);
    }

    public static String formatMean(double v) {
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
