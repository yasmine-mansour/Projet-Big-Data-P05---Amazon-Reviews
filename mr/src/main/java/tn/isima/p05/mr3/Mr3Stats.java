package tn.isima.p05.mr3;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

import org.apache.hadoop.io.Writable;

/**
 * Statistiques partielles d'un couple (produit, mois) : effectif, somme des notes (en dixiemes)
 * et effectifs des trois classes. Tout est additif : le Combiner peut fusionner sans perte.
 */
public class Mr3Stats implements Writable {
    public long count;
    public long sumTenths;
    public long low;
    public long neutral;
    public long high;

    public void setSingle(int ratingTenths) {
        count = 1L;
        sumTenths = ratingTenths;
        low = 0L;
        neutral = 0L;
        high = 0L;
        switch (Mr3Logic.classOf(ratingTenths)) {
            case Mr3Logic.CLASS_LOW:
                low = 1L;
                break;
            case Mr3Logic.CLASS_NEUTRAL:
                neutral = 1L;
                break;
            default:
                high = 1L;
                break;
        }
    }

    public void clear() {
        count = 0L;
        sumTenths = 0L;
        low = 0L;
        neutral = 0L;
        high = 0L;
    }

    public void merge(Mr3Stats o) {
        count += o.count;
        sumTenths += o.sumTenths;
        low += o.low;
        neutral += o.neutral;
        high += o.high;
    }

    @Override
    public void write(DataOutput out) throws IOException {
        out.writeLong(count);
        out.writeLong(sumTenths);
        out.writeLong(low);
        out.writeLong(neutral);
        out.writeLong(high);
    }

    @Override
    public void readFields(DataInput in) throws IOException {
        count = in.readLong();
        sumTenths = in.readLong();
        low = in.readLong();
        neutral = in.readLong();
        high = in.readLong();
    }
}
