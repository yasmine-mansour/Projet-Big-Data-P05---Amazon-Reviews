package tn.isima.p05.mr1;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.List;

import org.junit.Test;

/** Tests unitaires de la logique de MR1 : aucune dependance Hadoop, aucun cluster requis. */
public class Mr1LogicTest {

    @Test
    public void parsesValidSilverLine() {
        Mr1Logic.Record r = Mr1Logic.parse("abc123\tTOYA\tgreat fridge quiet");
        assertNotNull(r);
        assertEquals("abc123", r.reviewKey);
        assertEquals("TOYA", r.parentAsin);
        assertEquals("great fridge quiet", r.tokens);
    }

    @Test
    public void rejectsMalformedLines() {
        assertNull(Mr1Logic.parse(null));
        assertNull(Mr1Logic.parse(""));
        assertNull(Mr1Logic.parse("abc123\tTOYA"));                 // colonne manquante
        assertNull(Mr1Logic.parse("abc123\t\tgreat fridge"));       // produit vide
        assertNull(Mr1Logic.parse("\tTOYA\tgreat fridge"));         // cle d'avis vide
        assertNull(Mr1Logic.parse("abc123\tTO YA\tgreat fridge"));  // espace dans le produit
        assertNull(Mr1Logic.parse("abc123\tTOYA\tgreat\tfridge"));  // colonne en trop
    }

    @Test
    public void acceptsEmptyTokenListButSplitsToNothing() {
        Mr1Logic.Record r = Mr1Logic.parse("abc123\tTOYA\t");
        assertNotNull(r);
        assertTrue(Mr1Logic.splitTokens(r.tokens).isEmpty());
    }

    @Test
    public void splitsTokensIgnoringExtraSpaces() {
        List<String> t = Mr1Logic.splitTokens("  noisy not   work noisy ");
        assertEquals(Arrays.asList("noisy", "not", "work", "noisy"), t);
    }

    @Test
    public void tokenCountMatchesToyReview() {
        // avis 3 du corpus jouet : 9 tokens, dont "not" 3 fois et "noisy" 2 fois
        List<String> t = Mr1Logic.splitTokens("noisy not work noisy not sleep not recommended stars");
        assertEquals(9, t.size());
    }

    @Test
    public void compositeKeyUsesTabSeparator() {
        assertEquals("TOYA\tfridge", Mr1Logic.compositeKey("TOYA", "fridge"));
    }

    @Test
    public void minTfPolicyIsAppliedAfterCounting() {
        assertTrue(Mr1Logic.keep(1L, 1L));
        assertTrue(Mr1Logic.keep(3L, 2L));
        assertFalse(Mr1Logic.keep(1L, 2L));
    }
}
