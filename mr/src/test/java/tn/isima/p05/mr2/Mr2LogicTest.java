package tn.isima.p05.mr2;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** Tests unitaires de la logique de MR2 : aucune dependance Hadoop, aucun cluster requis. */
public class Mr2LogicTest {

    private static final double EPS = 1e-9;

    @Test
    public void parsesValidMr1Line() {
        Mr2Logic.Row r = Mr2Logic.parse("TOYA\tfridge\t2");
        assertNotNull(r);
        assertEquals("TOYA", r.parentAsin);
        assertEquals("fridge", r.term);
        assertEquals(2L, r.tf);
    }

    @Test
    public void rejectsMalformedLines() {
        assertNull(Mr2Logic.parse(null));
        assertNull(Mr2Logic.parse(""));
        assertNull(Mr2Logic.parse("TOYA\tfridge"));          // colonne manquante
        assertNull(Mr2Logic.parse("TOYA\tfridge\t2\textra")); // colonne en trop
        assertNull(Mr2Logic.parse("TOYA\tfridge\tdeux"));    // tf non numerique
        assertNull(Mr2Logic.parse("TOYA\tfridge\t0"));       // tf nul
        assertNull(Mr2Logic.parse("TOYA\tfridge\t-3"));      // tf negatif
        assertNull(Mr2Logic.parse("\tfridge\t2"));           // produit vide
        assertNull(Mr2Logic.parse("TOYA\t\t2"));             // terme vide
    }

    @Test
    public void tfidfMatchesHandComputedValues() {
        // N = 3 produits ; terme present dans 1 produit : idf = ln(4/2) = ln 2
        double ln2 = Math.log(2.0);
        assertEquals(ln2, Mr2Logic.tfidf(1L, 1L, 3L), EPS);
        assertEquals((1.0 + Math.log(2.0)) * ln2, Mr2Logic.tfidf(2L, 1L, 3L), EPS);
        assertEquals((1.0 + Math.log(3.0)) * ln2, Mr2Logic.tfidf(3L, 1L, 3L), EPS);
        // terme present dans 2 produits : idf = ln(4/3)
        assertEquals(Math.log(4.0 / 3.0), Mr2Logic.tfidf(1L, 2L, 3L), EPS);
    }

    @Test
    public void termPresentInAllProductsHasZeroWeight() {
        assertEquals(0.0, Mr2Logic.tfidf(5L, 3L, 3L), EPS);
    }

    @Test
    public void commonTermRanksBelowDistinctiveTermAtEqualTf() {
        assertTrue(Mr2Logic.tfidf(1L, 1L, 3L) > Mr2Logic.tfidf(1L, 2L, 3L));
    }

    @Test
    public void dfRangeCheck() {
        assertTrue(Mr2Logic.dfInRange(1L, 3L));
        assertTrue(Mr2Logic.dfInRange(3L, 3L));
        assertFalse(Mr2Logic.dfInRange(0L, 3L));
        assertFalse(Mr2Logic.dfInRange(4L, 3L));
    }

    @Test
    public void finiteCheckDetectsNanAndInfinity() {
        assertTrue(Mr2Logic.isFinite(1.5));
        assertFalse(Mr2Logic.isFinite(Double.NaN));
        assertFalse(Mr2Logic.isFinite(Double.POSITIVE_INFINITY));
    }

    @Test
    public void formatUsesDotAndSixDecimals() {
        assertEquals("0.693147", Mr2Logic.format(Math.log(2.0)));
        assertEquals("0.000000", Mr2Logic.format(0.0));
    }
}
