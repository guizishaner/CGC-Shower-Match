// One physical operator for finite and tail integration (note Eq. 117).
// The finite subtraction evaluates Q+C4 directly, without subtracting B twice.
// Keep its accepted small-D series; the tail keeps the frozen expm1 branches.
inline double note_q_value(double gw,double gr,double gu,double gup,double gru,double grup,
    bool add_constant=false, bool finite_series=true) {
    double N=gw+gr-gru-grup;
    double D=gw+gr-gu-gup;
    double B=exp(-gw-gr),F;
    if(finite_series && fabs(D)<=1.0e-4)
        F=B*(1.0+D/2.0+D*D/6.0+D*D*D/24.0+D*D*D*D/120.0);
    else if(D>0.)F=-exp(-gu-gup)*expm1(-D)/D;
    else if(D<0.)F=B*expm1(D)/D;
    else F=B;
    if(add_constant)return -exp(-gr)*N*F;
    return -exp(-gr)*(B+N*F);
}
