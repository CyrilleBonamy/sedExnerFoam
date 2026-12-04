/*---------------------------------------------------------------------------* \
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Settling velocity of the suspended sediment, built from two
    sub-dictionaries of suspensionProperties:
        fallModel      : single particle fall velocity Ufall0
        hindranceModel : hindrance function f(Cs, CsMax)
    Ufall(Cs) = Ufall0 * f(Cs, CsMax); the solver orients it along g.

\*---------------------------------------------------------------------------*/
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifndef SettlingModel_H
#define SettlingModel_H

#include "dictionary.H"
#include "runTimeSelectionTables.H"
#include "hindranceModel.H"
#include "fallModel.H"

namespace Foam
{

class settlingModel
{
protected:

    const dictionary& dict_;

    dictionary fallDict_;

    dictionary hindranceDict_;

    autoPtr<settlingModels::fallModel> fallModel_;

    autoPtr<settlingModels::hindranceModel> hindranceModel_;
    
public:

    //  Constructors

    //- Construct from dictionary
    settlingModel
    (
        const dictionary& dict
    );


    // Destructor
    
    virtual ~settlingModel();

    // Member functions

    //- Return the field of settling velocity
    tmp<Foam::volScalarField> Ufall
    (
        const volScalarField& C,
        const dimensionedScalar& Cmax,
        const dimensionedScalar& dS,
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& nuF,
        const dimensionedScalar& g
    ) const;
};

} // End namespace foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
