package tn.isima.p05.mr3;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

import org.junit.Test;

/** Tests unitaires de la logique de MR3 : aucun cluster requis. */
public class Mr3LogicTest {

    private static Mr3Logic.Parsed p(String line) {
        return Mr3Logic.parse(line);
    }

    @Test
    public void parsesValidSilverLine() {
        Mr3Logic.Parsed r = p("abc\tTOYA\t2023-02\t4.0");
        assertNotNull(r.review);
        assertNull(r.reject);
        assertEquals("TOYA", r.review.parentAsin);
        assertEquals("2023-02", r.review.month);
        assertEquals(40, r.review.ratingTenths);
    }

    @Test
    public void rejectsMalformedLines() {
        assertEquals(Mr3Logic.Reject.MALFORMED, p(null).reject);
        assertEquals(Mr3Logic.Reject.MALFORMED, p("").reject);
        assertEquals(Mr3Logic.Reject.MALFORMED, p("abc\tTOYA\t2023-02").reject);        // colonne manquante
        assertEquals(Mr3Logic.Reject.MALFORMED, p("abc\tTOYA\t2023-02\t4.0\tx").reject); // colonne en trop
        assertEquals(Mr3Logic.Reject.MALFORMED, p("abc\t\t2023-02\t4.0").reject);       // produit vide
        assertEquals(Mr3Logic.Reject.MALFORMED, p("abc\tTOYA\t2023-02\tquatre").reject); // note non numerique
        assertEquals(Mr3Logic.Reject.MALFORMED, p("abc\tTOYA\t2023-02\t4.25").reject);  // plus d'une decimale
    }

    @Test
    public void rejectsInvalidMonths() {
        assertEquals(Mr3Logic.Reject.BAD_MONTH, p("abc\tTOYA\t2023-13\t4.0").reject);
        assertEquals(Mr3Logic.Reject.BAD_MONTH, p("abc\tTOYA\t2023-00\t4.0").reject);
        assertEquals(Mr3Logic.Reject.BAD_MONTH, p("abc\tTOYA\t2023-2\t4.0").reject);
        assertEquals(Mr3Logic.Reject.BAD_MONTH, p("abc\tTOYA\t1989-12\t4.0").reject);
        assertEquals(Mr3Logic.Reject.BAD_MONTH, p("abc\tTOYA\t2023/02\t4.0").reject);
        assertTrue(Mr3Logic.validMonth("1990-01"));
        assertTrue(Mr3Logic.validMonth("2099-12"));
    }

    @Test
    public void rejectsOutOfRangeRatings() {
        assertEquals(Mr3Logic.Reject.RATING_OUT_OF_RANGE, p("abc\tTOYA\t2023-02\t6.0").reject);
        assertEquals(Mr3Logic.Reject.RATING_OUT_OF_RANGE, p("abc\tTOYA\t2023-02\t0.5").reject);
        assertEquals(Mr3Logic.Reject.RATING_OUT_OF_RANGE, p("abc\tTOYA\t2023-02\t-1").reject);
        assertEquals(Mr3Logic.Reject.RATING_OUT_OF_RANGE, p("abc\tTOYA\t2023-02\t5.1").reject);
        assertNotNull(p("abc\tTOYA\t2023-02\t1.0").review);
        assertNotNull(p("abc\tTOYA\t2023-02\t5.0").review);
    }

    @Test
    public void classBoundariesMatchSilverRule() {
        assertEquals(Mr3Logic.CLASS_LOW, Mr3Logic.classOf(10));
        assertEquals(Mr3Logic.CLASS_LOW, Mr3Logic.classOf(20));
        assertEquals(Mr3Logic.CLASS_NEUTRAL, Mr3Logic.classOf(25));
        assertEquals(Mr3Logic.CLASS_NEUTRAL, Mr3Logic.classOf(30));
        assertEquals(Mr3Logic.CLASS_NEUTRAL, Mr3Logic.classOf(34));
        assertEquals(Mr3Logic.CLASS_HIGH, Mr3Logic.classOf(35));
        assertEquals(Mr3Logic.CLASS_HIGH, Mr3Logic.classOf(50));
    }

    @Test
    public void exactSumAndMeanFormatting() {
        assertEquals("9.0", Mr3Logic.formatSum(90));
        assertEquals("4.5", Mr3Logic.formatSum(45));
        assertEquals("0.7", Mr3Logic.formatSum(7));
        assertEquals("4.500000", Mr3Logic.formatMean(Mr3Logic.mean(90, 2)));
    }

    @Test
    public void combinerMergeComputesTrueMeanNotMeanOfMeans() {
        // groupe A : une note 5.0 ; groupe B : trois notes 1.0. Moyenne vraie = 8/4 = 2.0 (pas (5+1)/2 = 3.0)
        Mr3Stats a = new Mr3Stats();
        a.setSingle(50);
        Mr3Stats b = new Mr3Stats();
        b.setSingle(10);
        Mr3Stats b2 = new Mr3Stats();
        b2.setSingle(10);
        Mr3Stats b3 = new Mr3Stats();
        b3.setSingle(10);
        b.merge(b2);
        b.merge(b3);
        Mr3Stats total = new Mr3Stats();
        total.merge(a);
        total.merge(b);
        assertEquals(4L, total.count);
        assertEquals(80L, total.sumTenths);
        assertEquals(2.0, Mr3Logic.mean(total.sumTenths, total.count), 1e-12);
        assertEquals(total.count, total.low + total.neutral + total.high);
    }

    @Test
    public void mergeIsAssociative() {
        Mr3Stats[] s = new Mr3Stats[4];
        int[] ratings = {50, 20, 30, 40};
        for (int i = 0; i < 4; i++) {
            s[i] = new Mr3Stats();
            s[i].setSingle(ratings[i]);
        }
        Mr3Stats left = new Mr3Stats();
        left.merge(s[0]);
        left.merge(s[1]);
        Mr3Stats right = new Mr3Stats();
        right.merge(s[2]);
        right.merge(s[3]);
        left.merge(right);
        Mr3Stats seq = new Mr3Stats();
        for (Mr3Stats x : s) {
            seq.merge(x);
        }
        assertEquals(seq.count, left.count);
        assertEquals(seq.sumTenths, left.sumTenths);
        assertEquals(seq.low, left.low);
        assertEquals(seq.neutral, left.neutral);
        assertEquals(seq.high, left.high);
    }

    @Test
    public void writableRoundTrip() throws IOException {
        Mr3Stats s = new Mr3Stats();
        s.setSingle(45);
        s.merge(s);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        s.write(new DataOutputStream(bos));
        Mr3Stats back = new Mr3Stats();
        back.readFields(new DataInputStream(new ByteArrayInputStream(bos.toByteArray())));
        assertEquals(s.count, back.count);
        assertEquals(s.sumTenths, back.sumTenths);
        assertEquals(s.high, back.high);
        assertFalse(back.low > 0);
    }
}
